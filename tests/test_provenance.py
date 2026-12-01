"""Provenance/lineage checks run before GPU/model loading."""

import copy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from repairlab.config import load
from repairlab.io import digest, freeze, read, sha, verify_run, write, write_jsonl
from repairlab.provenance import (
    checkpoint_reference,
    evaluation_identity,
    freeze_run,
    manifest,
    model_identity,
    parent_link,
    verify_checkpoint,
)


@pytest.fixture
def experiment(tmp_path):
    cfg = load(Path(__file__).resolve().parents[1] / "configs/pipeline.example.json")
    cfg["workspace"] = str(tmp_path / "workspace")
    model = tmp_path / "model"
    model.mkdir()
    write(model / "config.json", {"model_type": "fixture"})
    (model / "model.safetensors").write_bytes(b"weights")
    cfg["model"]["path"] = str(model)
    tasks = [dict(task_id="task-1", repo="owner/repo", split="train")]
    write(Path(cfg["workspace"]) / "tasks/catalog.json", dict(tasks=tasks))
    root = tmp_path / "run"
    return cfg, tasks, root


def checkpoint(root, provenance=None, parent=None):
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    write(adapter / "adapter_config.json", dict(r=16))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (root / "state.pt").write_bytes(b"optimizer-state")
    meta = dict(
        adapter=str(adapter),
        state=str(root / "state.pt"),
        updates=1,
        stage="sft",
        adapter_sha256=sha(adapter / "adapter_model.safetensors"),
        adapter_config_sha256=sha(adapter / "adapter_config.json"),
        state_sha256=sha(root / "state.pt"),
    )
    if provenance:
        meta.update(provenance=provenance, parent_checkpoint=parent)
    write(root / "metadata.json", meta)
    return meta


def test_freeze_resume_and_descriptive_git_identity(experiment):
    cfg, tasks, root = experiment
    identity = freeze_run(root, cfg, tasks, "grpo")
    assert identity["config_sha256"] == digest(cfg)
    assert identity["splits"]["train"]["tasks"] == 1
    assert identity["code"]["git_commit"]
    with patch(
        "repairlab.provenance.code_identity",
        return_value={"git_commit": "unrelated-docs-commit"},
    ):
        assert freeze_run(root, cfg, tasks, "grpo") == identity
    assert verify_run(root, cfg)["provenance"] == identity
    changed = copy.deepcopy(cfg)
    changed["grpo"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="configuration changed"):
        verify_run(root, changed)
    with pytest.raises(ValueError, match="changed"):
        freeze_run(root, changed, tasks, "grpo")


@pytest.mark.parametrize("asset", ["catalog", "model_metadata", "model_weights"])
def test_in_place_asset_changes_are_detected(experiment, asset):
    cfg, tasks, root = experiment
    freeze_run(root, cfg, tasks, "grpo")
    if asset == "catalog":
        write(Path(cfg["workspace"]) / "tasks/catalog.json", {"tasks": []})
    elif asset == "model_metadata":
        write(Path(cfg["model"]["path"]) / "config.json", {"model_type": "changed"})
    else:
        (Path(cfg["model"]["path"]) / "model.safetensors").write_bytes(
            b"new-weight-file-size"
        )
    with pytest.raises(ValueError, match="changed"):
        verify_run(root, cfg)


def test_sft_binds_actual_files_not_only_manifest(experiment):
    cfg, tasks, root = experiment
    data = Path(cfg["workspace"]) / "datasets/sft"
    for split in ("train", "holdout"):
        write_jsonl(data / (split + ".jsonl"), [dict(task_id=split)])
    write(
        data / "manifest.json",
        dict(
            model=cfg["model"],
            budget=cfg["budget"],
            train_sha256=sha(data / "train.jsonl"),
            holdout_sha256=sha(data / "holdout.jsonl"),
        ),
    )
    identity = freeze_run(root, cfg, tasks, "sft")
    assert len(identity["assets"]) == 4
    write_jsonl(data / "train.jsonl", [dict(task_id="changed")])
    with pytest.raises(ValueError, match="data asset changed"):
        verify_run(root, cfg)
    with pytest.raises(ValueError, match="SFT data hash changed"):
        freeze_run(root, cfg, tasks, "sft")


def test_initializer_links_sft_run_and_rejects_mutation(experiment, tmp_path):
    cfg, tasks, root = experiment
    source = manifest(cfg, tasks, "grpo")
    meta = checkpoint(tmp_path / "source", source)
    cfg["grpo"]["initial_adapter"] = meta["adapter"]
    identity = freeze_run(root, cfg, tasks, "grpo")
    assert (
        identity["initial_adapter"]["source_checkpoint"]["training_run_id"]
        == source["run_id"]
    )
    write(Path(meta["adapter"]) / "adapter_config.json", {"r": 32})
    with pytest.raises(
        ValueError, match="configuration changed|Initial adapter changed"
    ):
        verify_run(root, cfg)


@pytest.mark.parametrize(
    "asset", ["adapter_model.safetensors", "adapter_config.json", "state.pt"]
)
def test_checkpoint_verification_checks_weights_config_and_state(
    experiment, tmp_path, asset
):
    cfg, tasks, _ = experiment
    provenance = manifest(cfg, tasks, "grpo")
    meta = checkpoint(tmp_path / "checkpoint", provenance)
    assert (
        verify_checkpoint(meta, provenance)["training_run_id"] == provenance["run_id"]
    )
    target = (
        Path(meta["state"]) if asset == "state.pt" else Path(meta["adapter"]) / asset
    )
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed|does not match"):
        verify_checkpoint(meta, provenance)


def test_legacy_evaluation_is_explicit_and_legacy_resume_rejected(experiment, tmp_path):
    cfg, tasks, root = experiment
    meta = checkpoint(tmp_path / "legacy")
    evaluation = evaluation_identity(cfg, meta, tasks, "dev", 1)
    assert evaluation["checkpoint"]["provenance_status"] == "legacy_unknown"
    assert evaluation["checkpoint"]["training_run_id"] is None
    freeze(root, dict(config=cfg, tasks=tasks, stage="grpo"))
    with pytest.raises(ValueError, match="Legacy run"):
        freeze_run(root, cfg, tasks, "grpo")
    with pytest.raises(ValueError, match="Legacy run"):
        verify_run(root, cfg)
    with pytest.raises(ValueError, match="legacy training run"):
        verify_checkpoint(meta, manifest(cfg, tasks, "grpo"))


def test_evaluation_signature_binds_code_model_and_checkpoint(experiment, tmp_path):
    cfg, tasks, _ = experiment
    provenance = manifest(cfg, tasks, "grpo")
    first = checkpoint(tmp_path / "first", provenance)
    second = checkpoint(tmp_path / "second", provenance, parent_link(first))
    left = evaluation_identity(cfg, first, tasks, "dev", 1)
    right = evaluation_identity(cfg, second, tasks, "dev", 1)
    assert left["evaluation_id"] != right["evaluation_id"]
    assert right["checkpoint"]["parent"]["adapter_sha256"] == first["adapter_sha256"]
    assert "parent" not in parent_link(second)
    other = copy.deepcopy(cfg)
    other["evaluation"]["seed"] += 1
    assert (
        evaluation_identity(other, first, tasks, "dev", 1)["evaluation_id"]
        != left["evaluation_id"]
    )
    write(Path(cfg["model"]["path"]) / "config.json", {"model_type": "other"})
    with pytest.raises(ValueError, match="base model differs"):
        evaluation_identity(cfg, first, tasks, "dev", 1)


def test_remote_model_identity_does_not_claim_weight_verification():
    identity = model_identity(
        dict(path="nonexistent/model", revision="main", local_files_only=True)
    )
    assert identity["verification"] == "declared_model_id_only"


def test_evaluation_entrypoint_records_lineage_and_checks_before_cache(
    experiment, tmp_path
):
    from repairlab.evaluation import run as evaluation

    cfg, tasks, _ = experiment
    tasks[0]["split"] = "dev"
    provenance = manifest(cfg, tasks, "grpo")
    meta = checkpoint(tmp_path / "checkpoint", provenance)
    output = tmp_path / "evaluation"
    backend = SimpleNamespace()

    def rollout(task, config, sampler, tokenizer, seed, folder, **kwargs):
        assert (
            sampler.provenance["checkpoint"]["training_run_id"] == provenance["run_id"]
        )
        return dict(
            task_id=task["task_id"],
            resolved=True,
            regression=False,
            infrastructure_valid=True,
            turns=[],
            termination="Submitted",
        )

    with (
        patch.object(evaluation, "catalog", return_value=tasks),
        patch.object(evaluation, "tokenizer"),
        patch.object(
            evaluation, "engine", return_value=nullcontext("fixture")
        ) as engine,
        patch.object(evaluation, "Sampler", return_value=backend),
        patch.object(evaluation, "run", side_effect=rollout) as run,
    ):
        result = evaluation.evaluate(cfg, meta, output, k=1)
        assert result == read(output / "metrics.json")
        assert result["signature"] == backend.provenance["evaluation_id"]
        assert (
            result["provenance"]["checkpoint"]["training_run_id"]
            == provenance["run_id"]
        )
        assert evaluation.evaluate(cfg, meta, output, k=1) == result
        assert run.call_count == engine.call_count == 1
        Path(meta["adapter"], "adapter_model.safetensors").write_bytes(b"changed")
        with pytest.raises(ValueError, match="does not match"):
            evaluation.evaluate(cfg, meta, output, k=1)
        assert engine.call_count == 1


def test_worker_rejects_stale_config_before_loading_gpu(experiment, tmp_path):
    from repairlab.backends import worker

    cfg, tasks, root = experiment
    config_file = tmp_path / "config.json"
    cfg["_config_file"] = str(config_file)
    freeze_run(root, cfg, tasks, "grpo")
    changed = copy.deepcopy(cfg)
    changed["seed"] += 1
    write(config_file, changed)
    with patch(
        "sys.argv",
        [
            "worker",
            "--config",
            str(config_file),
            "--run",
            str(root),
            "--stage",
            "grpo",
            "--initialize",
        ],
    ):
        with patch("repairlab.backends.training.load") as gpu_load:
            with pytest.raises(ValueError, match="configuration changed"):
                worker.main()
            gpu_load.assert_not_called()
