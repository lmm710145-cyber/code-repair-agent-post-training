"""Strict, offline paired comparison of observed evaluation results."""

import math
from itertools import combinations
from pathlib import Path
from ..io import read, sha

CONTRACT = ("split", "sampling", "budget", "k", "seed", "taskset_digest")


def validate(result):
    for key in CONTRACT:
        if key not in result or result[key] is None:
            raise ValueError("Missing comparison contract: " + key)
    k = result["k"]
    if type(k) is not int or k not in (1, 5):
        raise ValueError("Comparison requires k=1 or k=5")
    rows = result["per_task"]
    if not rows or result["tasks"] != len(rows):
        raise ValueError("Missing tasks or inconsistent task count")
    for row in rows.values():
        first, any_success, attempts = (
            row[x] for x in ("first_success", "any_success", "attempts")
        )
        if type(first) is not bool or type(any_success) is not bool:
            raise ValueError("Success must be boolean")
        if type(attempts) is not int or not 1 <= attempts <= k:
            raise ValueError("Invalid attempt count")
        if (
            (first and (not any_success or attempts != 1))
            or (not any_success and attempts != k)
            or (attempts == 1 and first != any_success)
        ):
            raise ValueError("Incomplete or inconsistent stop-after-success results")
    for key, field in [("pass_at_1", "first_success"), ("pass_at_k", "any_success")]:
        expected = sum(row[field] for row in rows.values()) / len(rows)
        if not math.isfinite(result[key]) or abs(result[key] - expected) > 1e-12:
            raise ValueError("Aggregate differs from per-task results: " + key)
    if result["attempts"] != sum(row["attempts"] for row in rows.values()):
        raise ValueError("Aggregate attempt count differs")
    for key in ("input_tokens", "output_tokens"):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError("Invalid token cost")
        present = [key in row for row in rows.values()]
        if any(present):
            if not all(present) or any(
                type(row[key]) is not int or row[key] < 0 for row in rows.values()
            ):
                raise ValueError("Incomplete per-task token costs")
            if sum(row[key] for row in rows.values()) != result[key]:
                raise ValueError("Token cost totals differ")


def compare_stages(stages):
    if set(stages) != {"base", "sft", "grpo"}:
        raise ValueError("Expected base, sft and grpo")
    base = stages["base"]
    for result in stages.values():
        validate(result)
        for key in CONTRACT:
            if result[key] != base[key]:
                raise ValueError("Comparison differs in " + key)
        if set(result["per_task"]) != set(base["per_task"]):
            raise ValueError("Comparison needs identical task sets")
    summaries = {}
    for name, result in stages.items():
        summaries[name] = dict(
            tasks=result["tasks"],
            attempts=result["attempts"],
            pass_at_1=result["pass_at_1"],
            pass_at_k=result["pass_at_k"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            tokens_per_task=(result["input_tokens"] + result["output_tokens"])
            / result["tasks"],
            checkpoint=result.get("checkpoint"),
            provenance=result.get("provenance"),
            per_task_costs_available=all(
                "input_tokens" in row and "output_tokens" in row
                for row in result["per_task"].values()
            ),
        )
    pairs = {}
    for left, right in combinations(("base", "sft", "grpo"), 2):
        a, b = stages[left], stages[right]
        outcomes = {}
        for metric, field in [
            ("pass_at_1", "first_success"),
            ("pass_at_k", "any_success"),
        ]:
            buckets = {
                key: []
                for key in ("newly_solved", "regressed", "both_failed", "both_solved")
            }
            for task in sorted(a["per_task"]):
                x, y = a["per_task"][task][field], b["per_task"][task][field]
                key = (
                    "both_solved"
                    if x and y
                    else "regressed"
                    if x
                    else "newly_solved"
                    if y
                    else "both_failed"
                )
                buckets[key].append(task)
            outcomes[metric] = dict(
                delta_percentage_points=100 * (b[metric] - a[metric]), **buckets
            )
        pairs[left + "_to_" + right] = dict(
            outcomes=outcomes,
            input_tokens_delta=b["input_tokens"] - a["input_tokens"],
            output_tokens_delta=b["output_tokens"] - a["output_tokens"],
            attempts_delta=b["attempts"] - a["attempts"],
        )
    return dict(
        schema_version=1,
        contract={key: base[key] for key in CONTRACT},
        stages=summaries,
        pairs=pairs,
        note="Observed first-k success; token costs cover executed attempts, including early stopping. No statistical significance or training-cost claim.",
    )


def compare_files(base, sft, grpo):
    paths = dict(base=base, sft=sft, grpo=grpo)
    result = compare_stages({name: read(path) for name, path in paths.items()})
    result["sources"] = {
        name: dict(path=str(Path(path).resolve()), sha256=sha(path))
        for name, path in paths.items()
    }
    return result
