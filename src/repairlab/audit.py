"""Audit existing task, teacher and SFT artifacts without models or Docker.

Counts describe only the selected files. This does not recertify patches or
replace semantic review / tokenizer checks performed by ``sft prepare``.
"""

from collections import Counter, defaultdict
from pathlib import Path

from .config import workspace
from .io import jsonl, read, sha
from .sft.eligibility import exclusion_reason
from .tasks.schema import validate_catalog


def audit_data(cfg, trajectories=(), reviews=(), sft_dir=None):
    issues, inputs, hashes = [], [], {}

    def issue(code, source, **details):
        issues.append(dict(code=code, source=str(source), **details))

    def load(path, lines=False):
        path = Path(path).resolve()
        try:
            data = jsonl(path) if lines else read(path)
            hashes[path] = sha(path)
            inputs.append(dict(path=str(path), sha256=hashes[path]))
            return data
        except (OSError, ValueError) as exc:
            issue("unreadable_input", path, detail=str(exc))
            return None

    catalog_path = workspace(cfg, cfg["tasks"]["catalog"])
    data = load(catalog_path)
    tasks = data.get("tasks", []) if isinstance(data, dict) else []
    if not isinstance(tasks, list):
        issue("invalid_catalog", catalog_path)
        tasks = []
    if not tasks:
        issue("empty_catalog", catalog_path)
    by_id, repo_splits, id_splits = {}, defaultdict(set), defaultdict(set)
    for task in tasks:
        try:
            validate_catalog([task])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            issue("invalid_task", catalog_path, detail=str(exc))
            continue
        tid = task["task_id"]
        if tid in by_id:
            issue("duplicate_task_id", catalog_path, task_id=tid)
        by_id[tid] = task
        id_splits[tid].add(task["split"])
        repo_splits[task["repo"]].add(task["split"])
    for name, splits in repo_splits.items():
        if len(splits) > 1:
            issue(
                "repository_split_overlap",
                catalog_path,
                repo=name,
                splits=sorted(splits),
            )
    for name, splits in id_splits.items():
        if len(splits) > 1:
            issue(
                "task_split_overlap", catalog_path, task_id=name, splits=sorted(splits)
            )

    # Canonical file paths avoid counting overlapping roots and symlinks twice.
    roots = [Path(p).resolve() for p in trajectories]
    paths = set()
    for root in roots:
        if not root.exists():
            issue("missing_trajectory_root", root)
        found = [root] if root.is_file() else list(root.rglob("result.json"))
        paths.update(p.resolve() for p in found)
    records, trajectory_ids = {}, {}
    teacher_counts = Counter()
    covered_tasks = set()
    for path in sorted(paths):
        r = load(path)
        if not isinstance(r, dict):
            continue
        if r.get("phase") != "teacher":
            teacher_counts["non_teacher_files"] += 1
            continue
        teacher_counts["files"] += 1
        if not all(k in r for k in ("trajectory_id", "task_id", "turns", "resolved")):
            issue("invalid_teacher_record", path)
            continue
        rid, tid = r["trajectory_id"], r["task_id"]
        if (
            not isinstance(rid, str)
            or not isinstance(tid, str)
            or not isinstance(r["turns"], list)
            or any(
                not isinstance(t, dict) or t.get("turn_id") != i
                for i, t in enumerate(r["turns"])
            )
        ):
            issue("invalid_teacher_record", path)
            continue
        if rid in trajectory_ids:
            issue("duplicate_trajectory_id", path, trajectory_id=rid)
        trajectory_ids[rid] = path
        records[path] = r
        covered_tasks.add(tid)
        teacher_counts["resolved"] += bool(r["resolved"])
        teacher_counts["actions"] += len(r["turns"])
        if tid not in by_id:
            issue("unknown_trajectory_task", path, task_id=tid)
        elif by_id[tid]["split"] != "train":
            issue("non_train_teacher_task", path, task_id=tid)

    decisions = defaultdict(dict)
    decision_counts = Counter()
    invalid_reviews = set()
    for file in sorted({Path(p).resolve() for p in reviews}):
        for row in load(file, lines=True) or []:
            if not isinstance(row, dict):
                issue("invalid_review", file, detail="Expected an object")
                continue
            try:
                path = Path(row["trajectory"]).resolve()
                turn = row["turn"]
                if path not in records:
                    issue("review_source_not_scanned", file, trajectory=str(path))
                    continue
                r = records[path]
                if type(turn) is not int or not 0 <= turn < len(r["turns"]):
                    raise ValueError("Review turn is outside the trajectory")
                if turn in decisions[path]:
                    raise ValueError("Duplicate review decision")
                decisions[path][turn] = row
                decision_counts[row.get("decision", "missing")] += 1
                if row.get("trajectory_sha256") != hashes[path]:
                    raise ValueError("Reviewed trajectory hash changed")
                if row.get("task_id", r["task_id"]) != r["task_id"]:
                    raise ValueError("Review task does not match source")
                if row.get("decision") not in ("pending", "keep", "reject"):
                    raise ValueError("Unknown review decision")
                if row["decision"] != "pending" and (
                    not row.get("reviewer")
                    or not row.get("rationale")
                    or row.get("reviewer_kind") not in ("human", "assistant")
                ):
                    raise ValueError("Review lacks attribution or rationale")
            except (KeyError, TypeError, ValueError) as exc:
                issue("invalid_review", file, detail=str(exc))
                if isinstance(row.get("trajectory"), str):
                    invalid_reviews.add(Path(row["trajectory"]).resolve())

    statuses, status_by_path = Counter(), {}
    for path, r in records.items():
        rows = list(decisions[path].values())
        if path in invalid_reviews:
            status = "invalid_review"
        elif (
            len(rows) != len(r["turns"])
            or not rows
            or any(x["decision"] == "pending" for x in rows)
        ):
            status = "unreviewed_or_pending"
        elif r["task_id"] not in by_id or by_id[r["task_id"]]["split"] != "train":
            status = "ineligible_task"
        else:
            try:
                status = exclusion_reason(r, rows, cfg) or (
                    "eligible"
                    if any(x["decision"] == "keep" for x in rows)
                    else "no_kept_actions"
                )
            except (KeyError, TypeError, ValueError) as exc:
                issue("invalid_teacher_record", path, detail=str(exc))
                status = "invalid_record"
        statuses[status] += 1
        status_by_path[path] = status

    root = Path(sft_dir).resolve() if sft_dir else workspace(cfg, "datasets", "sft")
    sft = dict(present=root.exists(), partitions={}, samples=0)
    sample_keys, sample_tasks, sample_trajectories = {}, defaultdict(set), set()
    verified_sources = 0
    if sft_dir or root.exists():
        for partition in ("train", "holdout"):
            path = root / (partition + ".jsonl")
            rows = load(path, lines=True) or []
            tids, rids = set(), set()
            for index, row in enumerate(rows, 1):
                required = (
                    "task_id",
                    "repo",
                    "defect_type",
                    "trajectory_id",
                    "turn",
                    "source_sha256",
                    "input_ids",
                    "output_ids",
                )
                if not isinstance(row, dict) or any(k not in row for k in required):
                    issue("missing_sample_source_fields", path, line=index)
                    continue
                tid, rid, turn = row["task_id"], row["trajectory_id"], row["turn"]
                if (
                    not isinstance(tid, str)
                    or not isinstance(rid, str)
                    or type(turn) is not int
                ):
                    issue("invalid_sample_identity", path, line=index)
                    continue
                tids.add(tid)
                rids.add(rid)
                sample_tasks[tid].add(partition)
                sample_trajectories.add(rid)
                key = (rid, turn)
                if key in sample_keys:
                    issue(
                        "duplicate_sample",
                        path,
                        line=index,
                        other_partition=sample_keys[key],
                    )
                sample_keys[key] = partition
                if tid not in by_id:
                    issue("unknown_sample_task", path, line=index, task_id=tid)
                elif (
                    any(row[k] != by_id[tid][k] for k in ("repo", "defect_type"))
                    or by_id[tid]["split"] != "train"
                ):
                    issue("sample_task_mismatch", path, line=index, task_id=tid)
                source = trajectory_ids.get(rid)
                if source is None:
                    issue("missing_sample_source", path, line=index, trajectory_id=rid)
                    continue
                record = records[source]
                if row["source_sha256"] != hashes[source] or tid != record["task_id"]:
                    issue("sample_source_mismatch", path, line=index)
                    continue
                turns = {t["turn_id"]: t for t in record["turns"]}
                if turn not in turns or any(
                    row[k] != turns[turn].get(k) for k in ("input_ids", "output_ids")
                ):
                    issue("sample_tokens_mismatch", path, line=index)
                    continue
                if (
                    status_by_path[source] != "eligible"
                    or decisions[source].get(turn, {}).get("decision") != "keep"
                ):
                    issue("sample_not_approved", path, line=index)
                    continue
                verified_sources += 1
            sft["partitions"][partition] = dict(
                samples=len(rows), tasks=len(tids), trajectories=len(rids)
            )
            sft["samples"] += len(rows)
        for tid, partitions in sample_tasks.items():
            if len(partitions) > 1:
                issue("sft_task_split_overlap", root, task_id=tid)
        manifest_path = root / "manifest.json"
        manifest = load(manifest_path)
        if isinstance(manifest, dict):
            expected = dict(
                train_samples=sft["partitions"]["train"]["samples"],
                holdout_samples=sft["partitions"]["holdout"]["samples"],
                tasks=len(sample_tasks),
                trajectories=len(sample_trajectories),
            )
            for key, value in expected.items():
                if manifest.get(key) != value:
                    issue(
                        "manifest_count_mismatch",
                        manifest_path,
                        field=key,
                        actual=value,
                        recorded=manifest.get(key),
                    )
            for partition in ("train", "holdout"):
                path = root / (partition + ".jsonl")
                if path.exists() and manifest.get(partition + "_sha256") != sha(path):
                    issue("manifest_hash_mismatch", manifest_path, partition=partition)
            sft["recorded_exclusion_reasons"] = dict(
                Counter(x["reason"] for x in manifest.get("excluded", []))
            )
    sft.update(
        tasks=len(sample_tasks),
        trajectories=len(sample_trajectories),
        verified_source_samples=verified_sources,
    )
    return dict(
        schema_version=1,
        ok=not issues,
        inputs=inputs,
        tasks=dict(
            rows=len(tasks),
            unique_tasks=len(by_id),
            repositories=len(repo_splits),
            splits=dict(Counter(t["split"] for t in by_id.values())),
            defects=dict(Counter(t["defect_type"] for t in by_id.values())),
        ),
        teacher=dict(
            teacher_counts,
            unique_trajectories=len(trajectory_ids),
            tasks=len(covered_tasks),
            review_decisions=dict(decision_counts),
            eligibility=dict(statuses),
        ),
        sft=sft,
        issues=issues,
        scope=dict(
            trajectory_roots=[str(p) for p in roots],
            reviews=[str(p) for p in reviews],
            tokenizer_revalidated=False,
            patches_reexecuted=False,
        ),
    )
