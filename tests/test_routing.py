from __future__ import annotations

from types import SimpleNamespace

import pytest

from ocrmypdf_nuqta import routing


def test_documented_defaults_are_centralized():
    config = routing.DEFAULT_CONFIG
    assert config.min_chars_ratio == 0.35
    assert config.min_chars_per_line == 20
    assert config.near_empty_chars == 16
    assert config.ink_coverage_threshold == 0.005
    assert config.table_score_threshold == 0.5
    assert config.line_count_ratio == 0.6
    assert config.min_detected_lines == 3
    with pytest.raises(ValueError):
        routing.RoutingConfig(min_chars_ratio=1.5)
    with pytest.raises(ValueError):
        routing.RoutingConfig(min_chars_per_line=0)
    with pytest.raises(ValueError):
        routing.RoutingConfig(ink_coverage_threshold=-0.1)
    with pytest.raises(ValueError):
        routing.RoutingConfig(table_score_threshold=1.1)
    with pytest.raises(ValueError):
        routing.RoutingConfig(line_count_ratio=2.0)
    with pytest.raises(ValueError):
        routing.RoutingConfig(min_detected_lines=0)


def test_rule_a_low_text_volume_fires_below_ratio():
    obs = routing.PageObservation(
        text='نص قصير',
        detected_line_count=10,
    )
    escalation = routing.low_text_volume(obs)
    assert escalation is not None
    assert escalation.reason == routing.REASON_LOW_TEXT_VOLUME
    assert '70' in escalation.detail  # 10 lines x 20 chars x 0.35


def test_rule_a_does_not_fire_when_volume_is_sufficient_or_layout_unknown():
    # Exactly at the threshold (7 chars >= 1 line * 20 * 0.35) does not fire.
    assert routing.low_text_volume(
        routing.PageObservation(text='1234567', detected_line_count=1)
    ) is None
    assert routing.low_text_volume(
        routing.PageObservation(text='', detected_line_count=0)
    ) is None
    assert routing.low_text_volume(
        routing.PageObservation(text='', detected_line_count=None)
    ) is None


def test_rule_b_empty_text_on_inked_page_fires_for_empty_and_near_empty():
    empty = routing.PageObservation(text='', ink_coverage=0.10)
    escalation = routing.empty_text_with_ink(empty)
    assert escalation is not None
    assert escalation.reason == routing.REASON_EMPTY_TEXT

    near = routing.PageObservation(text='ا' * 16, ink_coverage=0.005)
    assert routing.empty_text_with_ink(near) is not None


def test_rule_b_does_not_fire_without_ink_or_with_real_text():
    assert routing.empty_text_with_ink(
        routing.PageObservation(text='', ink_coverage=0.001)
    ) is None
    assert routing.empty_text_with_ink(
        routing.PageObservation(text='', ink_coverage=None)
    ) is None
    assert routing.empty_text_with_ink(
        routing.PageObservation(text='ا' * 17, ink_coverage=0.5)
    ) is None


def test_rule_c_table_region_fires_using_warqa_layout_score():
    escalation = routing.table_detected(
        routing.PageObservation(table_scores=(0.992,))
    )
    assert escalation is not None
    assert escalation.reason == routing.REASON_TABLE
    assert '0.992' in escalation.detail

    assert routing.table_detected(
        routing.PageObservation(table_scores=(0.20,))
    ) is None
    assert routing.table_detected(routing.PageObservation()) is None


def test_rule_d_line_count_shortfall_fires_for_far_fewer_warqa_lines():
    obs = routing.PageObservation(
        text='text',
        warqa_line_count=2,
        detected_line_count=10,
    )
    escalation = routing.line_count_shortfall(obs)
    assert escalation is not None
    assert escalation.reason == routing.REASON_LINE_SHORTFALL

    # 6 of 10 lines is exactly the 0.6 ratio and is accepted.
    assert routing.line_count_shortfall(
        routing.PageObservation(
            text='text',
            warqa_line_count=6,
            detected_line_count=10,
        )
    ) is None
    # Pages with fewer than min_detected_lines skip the rule.
    assert routing.line_count_shortfall(
        routing.PageObservation(
            text='text',
            warqa_line_count=0,
            detected_line_count=2,
        )
    ) is None
    assert routing.line_count_shortfall(
        routing.PageObservation(text='', detected_line_count=None)
    ) is None


def test_decide_returns_all_named_reasons_in_rule_order():
    obs = routing.PageObservation(
        text='',
        warqa_line_count=0,
        table_scores=(0.97,),
        detected_line_count=12,
        ink_coverage=0.08,
    )
    escalations = routing.decide(obs)
    assert [e.reason for e in escalations] == [
        routing.REASON_LOW_TEXT_VOLUME,
        routing.REASON_EMPTY_TEXT,
        routing.REASON_TABLE,
        routing.REASON_LINE_SHORTFALL,
    ]
    assert routing.format_reasons(escalations) == (
        'low_text_volume,empty_text_on_inked_page,table_detected,line_count_shortfall'
    )


def test_normal_text_page_does_not_escalate():
    obs = routing.PageObservation(
        text='سطر عربي عادي طويل بما يكفي لعدم إثارة أي قاعدة ' * 3,
        warqa_line_count=2,
        table_scores=(),
        detected_line_count=2,
        ink_coverage=0.06,
    )
    assert routing.decide(obs) == []
    assert routing.format_reasons([]) == 'none'


def test_evaluate_page_collects_observation_and_escalates_table(monkeypatch):
    page = SimpleNamespace(
        text='نص الصفحة ' * 10,
        lines=(
            SimpleNamespace(text='سطر أول'),
            SimpleNamespace(text='   '),
            SimpleNamespace(text='سطر ثاني'),
        ),
        table_scores=(0.91,),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.04)
    observation, escalations = routing.evaluate_page(page, object())
    assert observation.text == page.text
    assert observation.warqa_line_count == 2
    assert observation.detected_line_count == 3
    assert observation.ink_coverage == 0.04
    assert [e.reason for e in escalations] == [routing.REASON_TABLE]


def test_run_stats_tracks_pages_fast_escalated_reasons_and_errors():
    stats = routing.RunStats()
    stats.record(engine='waraqa')
    stats.record(
        engine='nuqta',
        escalated=True,
        escalations=[routing.Escalation(routing.REASON_TABLE)],
    )
    stats.record(engine='nuqta', escalated=True, escalations=[
        routing.Escalation(routing.REASON_TABLE),
        routing.Escalation(routing.REASON_LINE_SHORTFALL),
    ])
    stats.record(engine='waraqa', error=True)
    line = stats.format()
    assert 'pages=4' in line
    assert 'fast=2' in line
    assert 'escalated=2' in line
    assert 'errors=1' in line
    assert 'table_detected:2' in line
    assert 'line_count_shortfall:1' in line


def test_should_escalate_cpu_gpu_force_and_budget():
    assert routing.should_escalate(cuda_available=True) == (True, 'cuda_available')
    assert routing.should_escalate(cuda_available=False) == (False, 'cpu_no_cuda')
    assert routing.should_escalate(cuda_available=False, force_escalation=True) == (
        True,
        'forced',
    )

    allowed, reason = routing.should_escalate(
        cuda_available=False, page_budget_seconds=600.0
    )
    assert allowed is False
    assert 'cpu_no_cuda_budget_exceeded' in reason
    assert '600s' in reason

    allowed, reason = routing.should_escalate(
        cuda_available=False,
        page_budget_seconds=routing.CPU_NUQTA_ESTIMATE_SECONDS,
    )
    assert allowed is True
    assert 'page_budget_allows' in reason


def test_env_force_escalation_values():
    for truthy in ('1', 'true', 'TRUE', 'yes', 'on', ' Yes '):
        assert routing.env_force_escalation({routing.FORCE_ESCALATION_ENV: truthy}) is True
    for falsy in ('', '0', 'false', 'no', 'off'):
        assert routing.env_force_escalation({routing.FORCE_ESCALATION_ENV: falsy}) is False
    assert routing.env_force_escalation({}) is False
