"""Page-level fast/accurate routing for :mod:`ocrmypdf_nuqta`.

Warqa is the fast full-page engine; Nuqta is the accurate engine.  Every
escalation threshold lives here, with the documented defaults below, so the
routing policy can be reviewed and unit-tested without opening an image or
starting either OCR engine.

The gate is deliberately page-level.  A page either stays on Warqa or is
re-read in full by Nuqta; line crops are never mixed between engines.
"""
from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from ._profiling import now as _profile_now, record as _profile_record

log = logging.getLogger(__name__)

# Named escalation reasons.  They are printed in the stderr summary and in the
# PDF metadata, so keep them short and stable.
REASON_LOW_TEXT_VOLUME = 'low_text_volume'
REASON_EMPTY_TEXT = 'empty_text_on_inked_page'
REASON_TABLE = 'table_detected'
REASON_LINE_SHORTFALL = 'line_count_shortfall'
REASON_WARAQA_ERROR = 'waraqa_error'

# Upper bound of measured CPU Nuqta page runtime (534-920 s/page in
# MEASUREMENTS.md).  On CPU without CUDA, auto mode escalates only when an
# explicit per-page time budget is at least this large or escalation is forced.
CPU_NUQTA_ESTIMATE_SECONDS = 920.0

FORCE_ESCALATION_ENV = 'OCRMYPDF_NUQTA_FORCE_ESCALATION'

_TRUTHY_ENV_VALUES = frozenset({'1', 'true', 'yes', 'on'})

REASON_NAMES = (
    REASON_LOW_TEXT_VOLUME,
    REASON_EMPTY_TEXT,
    REASON_TABLE,
    REASON_LINE_SHORTFALL,
    REASON_WARAQA_ERROR,
)


@dataclass(frozen=True)
class RoutingConfig:
    """Thresholds for escalating a Warqa page to Nuqta.

    The defaults are intentionally conservative: a false escalation only
    costs time, while keeping a bad Warqa page loses text.  They are not model
    settings and do not change either engine's inference configuration.

    Attributes:
        min_chars_ratio: Warqa text must contain at least this fraction of the
            expected text volume.  Expected volume is
            ``detected_line_count * min_chars_per_line``.  Default ``0.35``.
        min_chars_per_line: Per-line minimum used to estimate the expected
            text volume from detected line boxes.  Default ``20`` non-space
            characters, a low floor for a printed Arabic line.
        near_empty_chars: At or below this many non-space characters, a page
            with enough ink is treated as empty/near-empty.  Default ``16``.
        ink_coverage_threshold: Fraction of dark pixels above which a page is
            considered inked.  Default ``0.005`` (0.5%); a clean scanned text
            page is normally several percent.
        table_score_threshold: Minimum Warqa layout score for a ``table``
            asset to force Nuqta.  Default ``0.5``.
        line_count_ratio: Warqa's non-empty line count must reach at least this
            fraction of the detected line count.  Default ``0.6``.
        min_detected_lines: Do not apply the line-count rule to pages with
            fewer detected lines; a title page with one or two lines is not
            evidence of a failed read.  Default ``3``.
    """

    min_chars_ratio: float = 0.35
    min_chars_per_line: int = 20
    near_empty_chars: int = 16
    ink_coverage_threshold: float = 0.005
    table_score_threshold: float = 0.5
    line_count_ratio: float = 0.6
    min_detected_lines: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_chars_ratio <= 1.0:
            raise ValueError('min_chars_ratio must be between 0 and 1')
        if self.min_chars_per_line <= 0:
            raise ValueError('min_chars_per_line must be positive')
        if self.near_empty_chars < 0:
            raise ValueError('near_empty_chars must not be negative')
        if not 0.0 <= self.ink_coverage_threshold <= 1.0:
            raise ValueError('ink_coverage_threshold must be between 0 and 1')
        if not 0.0 <= self.table_score_threshold <= 1.0:
            raise ValueError('table_score_threshold must be between 0 and 1')
        if not 0.0 <= self.line_count_ratio <= 1.0:
            raise ValueError('line_count_ratio must be between 0 and 1')
        if self.min_detected_lines < 1:
            raise ValueError('min_detected_lines must be at least 1')


DEFAULT_CONFIG = RoutingConfig()


@dataclass(frozen=True)
class PageObservation:
    """The facts about one Warqa page that the gate is allowed to use."""

    text: str = ''
    warqa_line_count: int = 0
    table_scores: tuple[float, ...] = ()
    detected_line_count: int | None = None
    ink_coverage: float | None = None

    @property
    def text_chars(self) -> int:
        """Non-whitespace character count, the unit used by the gate."""
        return len(''.join(self.text.split()))


@dataclass(frozen=True)
class Escalation:
    """One failing rule and the evidence that triggered it."""

    reason: str
    detail: str = ''


def low_text_volume(
    observation: PageObservation,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> Escalation | None:
    """Rule (a): Warqa returned too little text for the detected line boxes."""
    detected = observation.detected_line_count
    if detected is None or detected <= 0:
        return None
    expected = detected * config.min_chars_per_line
    threshold = expected * config.min_chars_ratio
    if observation.text_chars >= threshold:
        return None
    return Escalation(
        REASON_LOW_TEXT_VOLUME,
        (
            f'{observation.text_chars} chars < {threshold:.0f} '
            f'({detected} lines x {config.min_chars_per_line} x '
            f'{config.min_chars_ratio})'
        ),
    )


def empty_text_with_ink(
    observation: PageObservation,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> Escalation | None:
    """Rule (b): empty/near-empty text on a page that clearly has ink."""
    if observation.text_chars > config.near_empty_chars:
        return None
    coverage = observation.ink_coverage
    if coverage is None or coverage < config.ink_coverage_threshold:
        return None
    return Escalation(
        REASON_EMPTY_TEXT,
        (
            f'{observation.text_chars} chars with ink coverage '
            f'{coverage:.3f} >= {config.ink_coverage_threshold}'
        ),
    )


def table_detected(
    observation: PageObservation,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> Escalation | None:
    """Rule (c): Warqa's layout model found a table region."""
    scores = [score for score in observation.table_scores if score >= config.table_score_threshold]
    if not scores:
        return None
    return Escalation(
        REASON_TABLE,
        f'table score {max(scores):.3f} >= {config.table_score_threshold}',
    )


def line_count_shortfall(
    observation: PageObservation,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> Escalation | None:
    """Rule (d): Warqa found far fewer text lines than the layout detector."""
    detected = observation.detected_line_count
    if detected is None or detected < config.min_detected_lines:
        return None
    threshold = detected * config.line_count_ratio
    if observation.warqa_line_count >= threshold:
        return None
    return Escalation(
        REASON_LINE_SHORTFALL,
        (
            f'{observation.warqa_line_count} lines < {threshold:.1f} '
            f'({config.line_count_ratio} x {detected} detected)'
        ),
    )


RULES = (
    low_text_volume,
    empty_text_with_ink,
    table_detected,
    line_count_shortfall,
)


def decide(
    observation: PageObservation,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> list[Escalation]:
    """Run every rule and return the named reasons that fired, in order."""
    escalations: list[Escalation] = []
    for rule in RULES:
        escalation = rule(observation, config)
        if escalation is not None:
            escalations.append(escalation)
    return escalations


def detected_line_count(image: Any) -> int | None:
    """Count line boxes with Nuqta's classical layout detector.

    Returns ``None`` when the optional layout dependencies are unavailable or
    the detector fails; rules that need this number are then skipped rather
    than guessing.
    """
    started = _profile_now()
    count: int | None = None
    try:
        try:
            from nuqta import segment_page
        except ImportError:  # pragma: no cover - base install includes OpenCV
            log.warning('Nuqta layout is unavailable; text-volume and line-count rules are disabled')
            return None
        try:
            count = len(segment_page(image).boxes)
            return count
        except Exception as exc:  # pragma: no cover - defensive around optional CV
            log.warning('Nuqta layout detection failed (%s); page-level rules are reduced', exc)
            return None
    finally:
        _profile_record('line_detection', started, line_count=count)


def ink_coverage(image: Any) -> float | None:
    """Return the fraction of dark pixels in *image*, or ``None`` on failure."""
    started = _profile_now()
    coverage: float | None = None
    try:
        try:
            import numpy as np

            gray = np.asarray(image.convert('L'), dtype=np.uint8)
        except Exception as exc:  # pragma: no cover - defensive around optional NumPy
            log.warning('Ink coverage could not be measured (%s)', exc)
            return None
        if gray.size == 0:
            coverage = 0.0
            return coverage
        coverage = float((gray < 128).mean())
        return coverage
    finally:
        _profile_record('ink_coverage', started, ink_coverage=coverage)


def evaluate_page(
    page: Any,
    image: Any,
    config: RoutingConfig = DEFAULT_CONFIG,
) -> tuple[PageObservation, list[Escalation]]:
    """Build the observation for one Warqa page and run the gate."""
    lines = list(getattr(page, 'lines', ()) or ())
    observation = PageObservation(
        text=str(getattr(page, 'text', '') or ''),
        warqa_line_count=sum(1 for line in lines if str(getattr(line, 'text', '') or '').strip()),
        table_scores=tuple(getattr(page, 'table_scores', ()) or ()),
        detected_line_count=detected_line_count(image),
        ink_coverage=ink_coverage(image),
    )
    return observation, decide(observation, config)


def env_force_escalation(environ: Any = None) -> bool:
    """Return True when ``OCRMYPDF_NUQTA_FORCE_ESCALATION`` is set to a truthy value."""
    env = os.environ if environ is None else environ
    value = str(env.get(FORCE_ESCALATION_ENV, '') or '').strip().lower()
    return value in _TRUTHY_ENV_VALUES


def should_escalate(
    *,
    cuda_available: bool,
    force_escalation: bool = False,
    page_budget_seconds: float | None = None,
    cpu_estimate_seconds: float = CPU_NUQTA_ESTIMATE_SECONDS,
) -> tuple[bool, str]:
    """Return ``(allowed, gate_reason)`` for auto-mode escalation to Nuqta.

    On CUDA GPUs, auto escalation stays enabled as before.  On CPU-only runs
    (where Nuqta takes 534-920 s/page, exceeding JabRef's 10-minute file
    timeout), escalation is suppressed unless explicitly forced or covered by
    an explicit per-page time budget.
    """
    if cuda_available:
        return True, 'cuda_available'
    if force_escalation:
        return True, 'forced'
    if page_budget_seconds is not None:
        if page_budget_seconds >= cpu_estimate_seconds:
            return (
                True,
                f'page_budget_allows({page_budget_seconds:g}s>={cpu_estimate_seconds:g}s)',
            )
        return (
            False,
            f'cpu_no_cuda_budget_exceeded({page_budget_seconds:g}s<{cpu_estimate_seconds:g}s)',
        )
    return False, 'cpu_no_cuda'


def format_reasons(escalations: Iterable[Escalation]) -> str:
    """Return a compact comma-separated reason list for logs and metadata."""
    reasons = [escalation.reason for escalation in escalations]
    return ','.join(reasons) if reasons else 'none'


@dataclass
class RunStats:
    """Cumulative counters for the one-line stderr routing summary."""

    pages: int = 0
    fast: int = 0
    escalated: int = 0
    errors: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    def record(
        self,
        *,
        engine: str,
        escalated: bool = False,
        escalations: Iterable[Escalation] = (),
        error: bool = False,
    ) -> None:
        self.pages += 1
        if escalated:
            self.escalated += 1
            for escalation in escalations:
                self.reasons[escalation.reason] += 1
        elif engine == 'waraqa':
            self.fast += 1
        if error:
            self.errors += 1

    def format(self) -> str:
        reasons = (
            ','.join(f'{reason}:{count}' for reason, count in sorted(self.reasons.items()))
            if self.reasons
            else 'none'
        )
        return (
            f'nuqta routing summary: pages={self.pages} fast={self.fast} '
            f'escalated={self.escalated} errors={self.errors} reasons={reasons}'
        )
