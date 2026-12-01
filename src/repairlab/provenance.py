"""File-backed experiment identity and checkpoint lineage, without GPU imports."""

import subprocess
from pathlib import Path

from .config import workspace
from .io import digest, freeze, read, runtime_sources, sha


def code_identity():
    source = Path(__file__).resolve().parent

    def git(*args):
        result = subprocess.run(
            ["git", "-C", str(source), *args], capture_output=True, text=True
        )
        return result.stdout.strip() if result.returncode == 0 else None

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain")
    except OSError:
        commit, dirty = None, None
    return dict(
        git_commit=commit,
        git_dirty=bool(dirty) if dirty is not None else None,
        runtime_sha256=digest(runtime_sources()),
    )


def adapter_identity(path):
    path = Path(path).resolve()
    result = dict(
        path=str(path),
        files={
            name: sha(path / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
    )
    metadata = path.parent / "metadata.json"
    if metadata.exists():
        source = read(metadata)
        if source.get("adapter_sha256") != result["files"]["adapter_model.safetensors"]:
            raise ValueError("Adapter does not match its source checkpoint metadata")
        if (
            source.get("adapter_config_sha256")
            and source["adapter_config_sha256"]
            != result["files"]["adapter_config.json"]
        ):
            raise ValueError("Adapter configuration changed from source checkpoint")
        result["source_checkpoint"] = dict(
            metadata_sha256=sha(metadata),
            training_run_id=source.get("provenance", {}).get("run_id"),
            updates=source.get("updates"),
            stage=source.get("stage"),
        )
    return result


def parent_link(meta):
    """Small immediate-parent reference; do not embed the entire ancestry chain."""
    return dict(
        adapter=meta["adapter"],
        adapter_sha256=meta["adapter_sha256"],
        adapter_config_sha256=meta.get("adapter_config_sha256"),
        training_run_id=meta.get("provenance", {}).get("run_id"),
        updates=meta.get("updates"),
        stage=meta.get("stage"),
    )


def model_identity(model):
    """Identify local metadata/shard inventory; do not pretend to hash GBs of weights."""
    path = Path(model["path"]).expanduser()
    result = dict(requested=dict(model), verification="declared_model_id_only")
    if path.is_dir():
        path = path.resolve()
        names = (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "generation_config.json",
        )
        metadata = sorted(
            {
                p
                for p in [*(path / n for n in names), *path.glob("*.index.json")]
                if p.is_file()
            }
        )
        weights = sorted(
            {*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin")}
        )
        result.update(
            resolved_path=str(path),
            metadata={p.name: sha(p) for p in metadata},
            weight_inventory={
                p.name: dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                for p in weights
            },
            verification="metadata_sha256_and_weight_file_stats",
        )
    return result


def manifest(cfg, tasks, stage):
    assets = [workspace(cfg, cfg["tasks"]["catalog"])]
    if stage == "sft":
        root = workspace(cfg, "datasets", "sft")
        data = read(root / "manifest.json")
        for split in ("train", "holdout"):
            path = root / (split + ".jsonl")
            if sha(path) != data[split + "_sha256"]:
                raise ValueError("SFT data hash changed: " + split)
            assets.append(path)
        if data["model"] != cfg["model"] or data["budget"] != cfg["budget"]:
            raise ValueError("SFT data/model/budget mismatch")
        assets.append(root / "manifest.json")
    initial = cfg.get(stage, {}).get("initial_adapter")
    initializer = adapter_identity(initial) if initial else None
    core = dict(
        schema_version=1,
        stage=stage,
        config_sha256=digest(cfg),
        runtime_sha256=digest(runtime_sources()),
        model=model_identity(cfg["model"]),
        initial_adapter=initializer,
        assets={str(p.resolve()): sha(p) for p in assets},
        taskset_sha256=digest(tasks),
        splits={
            split: dict(tasks=len(rows), sha256=digest(rows))
            for split in ("train", "dev", "test")
            for rows in [[t for t in tasks if t["split"] == split]]
        },
    )
    return dict(core, run_id=digest(core), code=code_identity())


def freeze_run(root, cfg, tasks, stage, **extra):
    current = manifest(cfg, tasks, stage)
    path = Path(root) / "run-config.json"
    if path.exists():
        previous = read(path).get("provenance")
        if previous is None:
            raise ValueError("Legacy run has no provenance; use a new run directory")
        if previous["run_id"] != current["run_id"]:
            raise ValueError(
                "Run config, data, model or initializer changed; use a new run directory"
            )
        # An unrelated Git commit does not change execution identity. Preserve
        # the code publication state captured when this run actually started.
        current = previous
    freeze(
        root, dict(config=cfg, tasks=tasks, stage=stage, provenance=current, **extra)
    )
    return current


def verify_manifest(provenance, cfg):
    if provenance["config_sha256"] != digest(cfg):
        raise ValueError("Run configuration changed")
    for path, expected in provenance["assets"].items():
        if sha(path) != expected:
            raise ValueError("Run data asset changed: " + path)
    if model_identity(cfg["model"]) != provenance["model"]:
        raise ValueError("Base model metadata or weight inventory changed")
    initial = provenance["initial_adapter"]
    if initial and adapter_identity(initial["path"]) != initial:
        raise ValueError("Initial adapter changed")


def checkpoint_reference(meta):
    actual = adapter_identity(meta["adapter"])
    if actual["files"]["adapter_model.safetensors"] != meta["adapter_sha256"]:
        raise ValueError("Checkpoint adapter weights changed")
    if (
        meta.get("adapter_config_sha256")
        and actual["files"]["adapter_config.json"] != meta["adapter_config_sha256"]
    ):
        raise ValueError("Checkpoint adapter configuration changed")
    if meta.get("state_sha256") and sha(meta["state"]) != meta["state_sha256"]:
        raise ValueError("Checkpoint optimizer state changed")
    provenance = meta.get("provenance")
    return dict(
        adapter=actual,
        updates=meta.get("updates"),
        stage=meta.get("stage"),
        training_run_id=provenance["run_id"] if provenance else None,
        training_provenance=provenance,
        provenance_status="recorded" if provenance else "legacy_unknown",
        parent=meta.get("parent_checkpoint"),
    )


def verify_checkpoint(meta, provenance=None):
    reference = checkpoint_reference(meta)
    if provenance is not None and reference["training_run_id"] != provenance["run_id"]:
        raise ValueError("Checkpoint belongs to another or legacy training run")
    return reference


def evaluation_identity(cfg, meta, tasks, split, k):
    checkpoint = checkpoint_reference(meta)
    current_model = model_identity(cfg["model"])
    if meta.get("provenance") and current_model != meta["provenance"]["model"]:
        raise ValueError("Evaluation base model differs from training")
    record = dict(
        schema_version=1,
        code=code_identity(),
        config_sha256=digest(cfg),
        model=current_model,
        checkpoint=checkpoint,
        taskset_sha256=digest(tasks),
        catalog_sha256=sha(workspace(cfg, cfg["tasks"]["catalog"])),
        split=split,
        k=k,
    )
    # The executed code hash is material; Git publication metadata is descriptive.
    key = dict(record, code={"runtime_sha256": record["code"]["runtime_sha256"]})
    return dict(record, evaluation_id=digest(key))
