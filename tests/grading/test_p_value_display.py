"""Markdown p-values keep four decimals, except a tiny positive value that would show as zero."""

import json
from dataclasses import replace
from pathlib import Path

from gonzago.grading.compare import Comparison
from gonzago.grading.stats import mcnemar_exact
from gonzago.reports.build import ExperimentReport, build_report
from gonzago.reports.render import render_json, render_markdown, report_id
from tests.grading.test_report import run_scripted

TWENTY_PAIRS = mcnemar_exact(0, 20)
BELOW_BOUNDARY = 4.9999999999999996e-05
AT_BOUNDARY = 5e-05


def _with_p_value(report: ExperimentReport, value: float | None) -> ExperimentReport:
    comparison: Comparison = replace(report.comparison.comparisons[0], p_value=value)
    return replace(
        report,
        comparison=replace(
            report.comparison,
            comparisons=(comparison, *report.comparison.comparisons[1:]),
        ),
    )


def _p_cell(markdown: str, report: ExperimentReport) -> str:
    item = report.comparison.comparisons[0]
    prefix = (
        f"| {item.name} | {item.role} | "
        f"{'—' if item.task_group is None else item.task_group} | "
        f"{'—' if item.budget_level is None else item.budget_level} | "
        f"{item.method} | {item.n} | "
        f"{'pairs' if item.method == 'mcnemar' else 'runs'} | {item.excluded} | "
    )
    [line] = [row for row in markdown.splitlines() if row.startswith(prefix)]
    return line.rsplit("|", 2)[1].strip()


def test_a_twenty_discordant_pair_p_value_uses_scientific_notation(tmp_path: Path) -> None:
    report = _with_p_value(build_report(run_scripted(tmp_path)), TWENTY_PAIRS)
    markdown = render_markdown(report)

    assert TWENTY_PAIRS == 1.9073486328125e-06
    assert f"{TWENTY_PAIRS:.4f}" == "0.0000"
    assert _p_cell(markdown, report) == "1.9073e-06"


def test_the_rounding_boundary_keeps_four_decimals_until_zero(tmp_path: Path) -> None:
    report = build_report(run_scripted(tmp_path))

    assert f"{BELOW_BOUNDARY:.4f}" == "0.0000"
    assert f"{AT_BOUNDARY:.4f}" == "0.0001"
    below = _with_p_value(report, BELOW_BOUNDARY)
    at = _with_p_value(report, AT_BOUNDARY)
    ordinary = _with_p_value(report, 0.25)
    certain = _with_p_value(report, 1.0)

    assert _p_cell(render_markdown(below), below) == "5.0000e-05"
    assert _p_cell(render_markdown(at), at) == "0.0001"
    assert _p_cell(render_markdown(ordinary), ordinary) == "0.2500"
    assert _p_cell(render_markdown(certain), certain) == "1.0000"


def test_true_zero_and_an_untested_comparison_keep_their_current_text(tmp_path: Path) -> None:
    report = build_report(run_scripted(tmp_path))
    zero = _with_p_value(report, 0.0)
    untested = _with_p_value(report, None)

    assert _p_cell(render_markdown(zero), zero) == "0.0000"
    assert _p_cell(render_markdown(untested), untested) == "not tested"


def test_json_and_the_report_id_keep_the_numeric_p_value(tmp_path: Path) -> None:
    report = build_report(run_scripted(tmp_path))
    original_json = render_json(report)
    original_id = report_id(report)
    payload = json.loads(original_json)
    shown = _with_p_value(report, TWENTY_PAIRS)
    tiny_json = json.loads(render_json(shown))
    markdown = render_markdown(shown)

    assert original_id == payload["report_id"]
    saved = payload["comparison"]["comparisons"][0]["p_value"]
    assert saved == report.comparison.comparisons[0].p_value
    assert tiny_json["comparison"]["comparisons"][0]["p_value"] == TWENTY_PAIRS
    assert report_id(shown) == tiny_json["report_id"]
    assert report_id(shown) != original_id
    assert _p_cell(markdown, shown) == "1.9073e-06"
    assert isinstance(tiny_json["comparison"]["comparisons"][0]["p_value"], float)
