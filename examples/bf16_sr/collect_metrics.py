"""Gather and validate the A-group records emitted by a completed run."""

import argparse
import ast
import csv
import json
import math
import re
import statistics
from pathlib import Path

PROFILE = re.compile(r"\bbaseline_(static|optimizer|memory) (\{.*\})")
METRIC = re.compile(r" - (rollout|perf|step|eval) (\d+): (\{.*\})")


def collect(log_path, rollout_count):
    static = None
    records = {kind: {} for kind in ("optimizer", "memory", "rollout", "perf", "step", "eval")}
    driver_time = None
    with log_path.open() as log:
        for line in log:
            profile_match = PROFILE.search(line)
            if profile_match:
                kind, payload = profile_match.groups()
                entry = json.loads(payload)
                if kind == "static":
                    static = entry
                else:
                    records[kind][entry["rollout_id"]] = entry
                continue
            metric_match = METRIC.search(line)
            if metric_match:
                kind, rollout, payload = metric_match.groups()
                records[kind].setdefault(int(rollout), {}).update(ast.literal_eval(payload))
            driver_match = re.fullmatch(r"baseline_driver_complete elapsed_seconds=(\d+\.\d+)\s*", line)
            if driver_match:
                driver_time = float(driver_match[1])

    assert driver_time is not None, "Driver completion was not logged"
    assert static and static["optimizer_cpu_offload"] is False, "CUDA optimizer state was not verified"
    assert all(static[name] > 0 for name in ("model_bf16_bytes", "adam_moments_fp32_bytes"))
    if static.get("bf16_adam_rounding"):
        assert static["master_fp32_bytes"] == 0
    else:
        assert static["master_fp32_bytes"] > 0
    for kind in ("optimizer", "memory", "rollout", "perf", "step"):
        assert set(records[kind]) == set(range(rollout_count)), f"Incomplete {kind}: {sorted(records[kind])}"
    assert rollout_count - 1 in records["eval"], "Final scheduled GSM8K evaluation did not complete"

    rows = []
    for idx in range(rollout_count):
        row = {
            "rollout_id": idx,
            "raw_reward": records["rollout"][idx]["rollout/raw_reward"],
            "train_kl": records["step"][idx]["train/kl_loss"],
            "actor_train_s": records["perf"][idx]["perf/actor_train_time"],
            "rollout_s": records["perf"][idx]["perf/rollout_time"],
            "end_to_end_step_s": records["perf"][idx]["perf/step_time"],
            "optimizer_step_ms": records["optimizer"][idx]["optimizer_step_ms"],
            "actor_peak_allocated_bytes": records["memory"][idx]["peak_allocated_bytes"],
            "actor_peak_reserved_bytes": records["memory"][idx]["peak_reserved_bytes"],
        }
        assert all(math.isfinite(value) for value in row.values()), f"Non-finite metrics for rollout {idx}"
        rows.append(row)

    eval_rows = [
        {"rollout_id": idx, "gsm8k_accuracy": entry["eval/gsm8k"]} for idx, entry in sorted(records["eval"].items())
    ]
    steady_state = rows[5:] if len(rows) > 5 else rows
    summary = {
        "completed_rollouts": rollout_count,
        "driver_seconds": driver_time,
        "static": static,
        "max_actor_allocated_bytes": max(row["actor_peak_allocated_bytes"] for row in rows),
        "max_actor_reserved_bytes": max(row["actor_peak_reserved_bytes"] for row in rows),
        "median_actor_train_s": statistics.median(row["actor_train_s"] for row in steady_state),
        "median_rollout_s": statistics.median(row["rollout_s"] for row in steady_state),
        "median_end_to_end_step_s": statistics.median(row["end_to_end_step_s"] for row in steady_state),
        "median_optimizer_step_ms": statistics.median(row["optimizer_step_ms"] for row in steady_state),
        "excluded_warmup_rollouts_for_median": len(rows) - len(steady_state),
        "evaluation": eval_rows,
    }
    return rows, eval_rows, summary


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rollouts", type=int, required=True)
    args = parser.parse_args()
    rows, eval_rows, summary = collect(args.log, args.rollouts)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rollout-metrics.csv", rows)
    write_csv(args.output / "eval-metrics.csv", eval_rows)
    result = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
