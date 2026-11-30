"""Audit tests use artifacts only: no model, network or Docker required."""

import json
import subprocess
import sys
from pathlib import Path

from repairlab.audit import audit_data
from repairlab.config import load
from repairlab.io import sha, write, write_jsonl


def artifacts(tmp_path):
    cfg = load(Path(__file__).resolve().parents[1] / "configs/pipeline.example.json")
    cfg["workspace"] = str(tmp_path)
    task = dict(
        task_id="t1",
        repo="owner/repo",
        split="train",
        defect_type="api_contract",
        problem_statement="fixture",
        image="fixture",
        snapshot="snapshot.tar",
        snapshot_sha256="fixture",
        production_paths=["src"],
        test_paths=["tests"],
        source_review={"status": "approved"},
    )
    write(tmp_path / "tasks/catalog.json", {"tasks": [task]})
    turn = dict(
        turn_id=0,
        content="fixture",
        input_ids=[1],
        output_ids=[2],
        actions=[{"command": "pwd"}],
        execution=None,
    )
    record = dict(
        trajectory_id="trajectory-1",
        task_id="t1",
        phase="teacher",
        resolved=True,
        turns=[turn],
    )
    source = tmp_path / "runs/teacher/t1/result.json"
    write(source, record)
    review = dict(
        trajectory=str(source),
        trajectory_sha256=sha(source),
        task_id="t1",
        turn=0,
        decision="keep",
        reviewer="fixture",
        reviewer_kind="human",
        rationale="fixture",
    )
    review_file = tmp_path / "reviews.jsonl"
    write_jsonl(review_file, [review])
    row = dict(
        task_id="t1",
        repo=task["repo"],
        defect_type=task["defect_type"],
        trajectory_id=record["trajectory_id"],
        turn=0,
        source_sha256=sha(source),
        input_ids=[1],
        output_ids=[2],
    )
    sft = tmp_path / "datasets/sft"
    write_jsonl(sft / "train.jsonl", [row])
    write_jsonl(sft / "holdout.jsonl", [])
    write(
        sft / "manifest.json",
        dict(
            train_samples=1,
            holdout_samples=0,
            tasks=1,
            trajectories=1,
            train_sha256=sha(sft / "train.jsonl"),
            holdout_sha256=sha(sft / "holdout.jsonl"),
            excluded=[],
        ),
    )
    return cfg, task, source, review, review_file, row


def codes(report):
    return {x["code"] for x in report["issues"]}


def test_counts_and_overlapping_roots_are_not_double_counted(tmp_path):
    cfg, _, source, _, review_file, _ = artifacts(tmp_path)
    report = audit_data(cfg, [tmp_path / "runs", source.parent, source], [review_file])
    assert report["ok"]
    assert report["tasks"]["unique_tasks"] == 1
    assert report["teacher"]["files"] == 1
    assert report["teacher"]["eligibility"] == {"eligible": 1}
    assert report["sft"]["verified_source_samples"] == 1


def test_leakage_and_duplicate_samples_are_reported_together(tmp_path):
    cfg, task, source, _, review_file, row = artifacts(tmp_path)
    write(tmp_path / "tasks/catalog.json", {"tasks": [task, dict(task, split="test")]})
    write_jsonl(tmp_path / "datasets/sft/holdout.jsonl", [row])
    report = audit_data(cfg, [source], [review_file])
    assert not report["ok"]
    assert {
        "duplicate_task_id",
        "task_split_overlap",
        "repository_split_overlap",
        "sft_task_split_overlap",
        "duplicate_sample",
        "manifest_count_mismatch",
    } <= codes(report)


def test_missing_and_changed_sources_do_not_validate_samples(tmp_path):
    cfg, _, source, _, review_file, row = artifacts(tmp_path)
    row["trajectory_id"] = "missing"
    write_jsonl(tmp_path / "datasets/sft/train.jsonl", [row])
    report = audit_data(cfg, [source], [review_file])
    assert "missing_sample_source" in codes(report)
    row["trajectory_id"] = "trajectory-1"
    row["output_ids"] = [99]
    write_jsonl(tmp_path / "datasets/sft/train.jsonl", [row])
    assert "sample_tokens_mismatch" in codes(audit_data(cfg, [source], [review_file]))


def test_pending_rejected_and_stale_reviews(tmp_path):
    cfg, _, source, review, review_file, _ = artifacts(tmp_path)
    for decision, expected in [
        ("pending", "unreviewed_or_pending"),
        ("reject", "trajectory_has_rejected_actions"),
    ]:
        write_jsonl(review_file, [dict(review, decision=decision)])
        report = audit_data(cfg, [source], [review_file])
        assert report["teacher"]["eligibility"] == {expected: 1}
        assert "sample_not_approved" in codes(report)
    write_jsonl(review_file, [dict(review, trajectory_sha256="stale")])
    report = audit_data(cfg, [source], [review_file])
    assert report["teacher"]["eligibility"] == {"invalid_review": 1}
    assert "invalid_review" in codes(report)


def test_failed_trajectory_uses_same_exclusion_as_prepare(tmp_path):
    cfg, _, source, review, review_file, _ = artifacts(tmp_path)
    record = json.loads(source.read_text())
    record["resolved"] = False
    write(source, record)
    write_jsonl(review_file, [dict(review, trajectory_sha256=sha(source))])
    report = audit_data(cfg, [source], [review_file])
    assert report["teacher"]["eligibility"] == {"final_failure_or_behavior_events": 1}


def test_catalog_only_and_explicit_missing_inputs(tmp_path):
    cfg = load(Path(__file__).resolve().parents[1] / "configs/pipeline.example.json")
    cfg["workspace"] = str(tmp_path)
    report = audit_data(cfg, [tmp_path / "missing"], sft_dir=tmp_path / "absent")
    assert not report["ok"]
    assert {"unreadable_input", "empty_catalog", "missing_trajectory_root"} <= codes(
        report
    )


def test_cli_writes_report_and_returns_nonzero_for_invalid_data(tmp_path):
    cfg, _, _, _, _, _ = artifacts(tmp_path)
    path = tmp_path / "config.json"
    write(path, cfg)
    output = tmp_path / "audit.json"
    command = [
        sys.executable,
        "-m",
        "repairlab.cli",
        "--config",
        str(path),
        "audit-data",
        "--output",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2  # Existing SFT files have unscanned sources.
    assert json.loads(output.read_text()) == json.loads(result.stdout)
    assert "missing_sample_source" in codes(json.loads(output.read_text()))
