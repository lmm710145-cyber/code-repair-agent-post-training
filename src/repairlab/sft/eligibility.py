"""Shared trajectory-level filtering for SFT preparation and read-only audits."""

from ..grpo.reward import behavior


def exclusion_reason(record, reviews, cfg):
    if not record["resolved"] or behavior(record, cfg)["events"]:
        return "final_failure_or_behavior_events"
    if cfg["sft"]["whole_trajectory_only"] and any(
        r["decision"] != "keep" for r in reviews
    ):
        return "trajectory_has_rejected_actions"
    return None
