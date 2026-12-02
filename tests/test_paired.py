import copy
import json
import subprocess
import sys

import pytest
from repairlab.evaluation.metrics import summarize
from repairlab.evaluation.paired import compare_stages


def report(successes, k=5):
    rows = {}
    for i, at in enumerate(successes):
        rows[str(i)] = [
            dict(
                resolved=j == at,
                infrastructure_valid=True,
                regression=False,
                termination="Submitted",
                turns=[dict(input_ids=[1, 2], output_ids=[3])],
            )
            for j in range(1, (at or k) + 1)
        ]
    return dict(
        summarize(rows, k),
        split="test",
        sampling={"temperature": 0.7},
        budget={"max_turns": 10},
        seed=42,
        taskset_digest="fixture",
    )


def stages():
    return dict(
        base=report([1, 0, 0, 0]), sft=report([0, 2, 1, 0]), grpo=report([0, 1, 1, 0])
    )


def test_paired_success_costs_and_early_stop():
    result = compare_stages(stages())
    pair = result["pairs"]["base_to_sft"]
    assert pair["outcomes"]["pass_at_1"]["delta_percentage_points"] == 0
    assert pair["outcomes"]["pass_at_k"]["delta_percentage_points"] == 25
    assert pair["outcomes"]["pass_at_k"]["newly_solved"] == ["1", "2"]
    assert pair["outcomes"]["pass_at_k"]["regressed"] == ["0"]
    assert pair["outcomes"]["pass_at_k"]["both_failed"] == ["3"]
    assert pair["attempts_delta"] == -3
    assert pair["input_tokens_delta"] == -6
    assert result["stages"]["base"]["attempts"] == 16


@pytest.mark.parametrize(
    "field", ["seed", "split", "budget", "sampling", "k", "taskset_digest"]
)
def test_contract_mismatch(field):
    data = stages()
    data["sft"][field] = None
    with pytest.raises(ValueError):
        compare_stages(data)


@pytest.mark.parametrize(
    "mutation", ["missing", "incomplete", "aggregate", "tokens", "nan"]
)
def test_reject_bad_results(mutation):
    data = stages()
    r = data["sft"]
    if mutation == "missing":
        del r["per_task"]["0"]
    if mutation == "incomplete":
        r["per_task"]["0"]["attempts"] = 1
    if mutation == "aggregate":
        r["pass_at_1"] = 0.9
    if mutation == "tokens":
        r["input_tokens"] += 1
    if mutation == "nan":
        r["pass_at_1"] = float("nan")
    with pytest.raises(ValueError):
        compare_stages(data)


def test_legacy_costs_and_k1():
    data = {name: report([1, 0], 1) for name in ("base", "sft", "grpo")}
    for r in data.values():
        for row in r["per_task"].values():
            del row["input_tokens"]
            del row["output_tokens"]
    assert not compare_stages(data)["stages"]["base"]["per_task_costs_available"]


def test_cli_without_pipeline_config(tmp_path):
    paths = []
    for name, result in stages().items():
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(result))
        paths.extend(["--" + name, str(path)])
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "repairlab.cli",
            "--config",
            "missing.json",
            "compare-stages",
            *paths,
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["sources"]["base"]["sha256"]
