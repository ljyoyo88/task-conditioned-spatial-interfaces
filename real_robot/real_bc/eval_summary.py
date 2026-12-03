"""Frozen paired placement order, Wilson intervals and trial failure accounting."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from .deploy_bc import OUTCOMES
from .io_utils import read_json, write_json
from .trial_metrics import aggregate_metrics, validate_metrics

CONDITIONS = ("none", "low", "high")


def load_trial_record(path):
    """Recover height-check counts from flushed logs, including incomplete trials."""
    row = read_json(path)
    control = Path(path).with_name("control.jsonl")
    if control.is_file():
        checks = []
        lines = control.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                row["control_log_truncated"] = True
                break
            if event.get("phase") == "z_floor":
                checks.append(event)
        if checks:
            row.update(z_floor_checks=len(checks), z_floor_triggers=sum(bool(x["triggered"]) for x in checks),
                       z_floor_failures=sum(not x["valid"] for x in checks))
    return row


def wilson(k, n, z=1.959963984540054):
    if not 0 <= k <= n:
        raise ValueError("Require 0 <= successes <= attempts")
    if n == 0:
        return [None, None]
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def make_plan(placements, training_episodes, seed=17):
    if seed not in (17, 18, 19):
        raise ValueError("Unsupported model seed")
    training = {(row["condition"], str(row["placement"])) for row in training_episodes}
    trials = []
    for condition in CONDITIONS:
        selected = placements.get(condition)
        if not isinstance(selected, list) or len(selected) != 5 or len(set(map(str, selected))) != 5:
            raise ValueError(f"Need five distinct predeclared {condition} placements")
        for placement in selected:
            if (condition, str(placement)) in training:
                raise ValueError(f"Test placement overlaps training: {condition}/{placement}")
            pair_index = len(trials) // 2
            arms = ("S", "SG") if pair_index % 2 == 0 else ("SG", "S")
            for arm in arms:
                trials.append({"trial_id": f"trial_{len(trials) + 1:03d}", "pair_id": str(pair_index),
                               "condition": condition, "placement": str(placement), "arm": arm, "seed": seed})
    return {"seed": seed, "placements_per_condition": 5, "trials": trials,
            "note": "IDs checked for train overlap; operator must verify physical test locations are distinct and in range"}


def summarize(records, plan=None):
    formal = []
    seen = set()
    for row in records:
        if type(row.get("dry_run")) is not bool:
            raise ValueError("Each trial must explicitly declare dry_run")
        if row["dry_run"]:
            continue
        if row.get("practice_only", False):
            continue
        identity = (row["run_id"], row["trial_id"])
        if identity in seen:
            raise ValueError(f"Duplicate trial identity: {identity}")
        seen.add(identity)
        if row["arm"] not in ("S", "SG") or row["condition"] not in CONDITIONS:
            raise ValueError("Unexpected arm/condition")
        if row.get("outcome") not in (*OUTCOMES, None):
            raise ValueError(f"Unknown outcome: {row.get('outcome')}")
        validate_metrics(row)
        formal.append(row)

    def aggregate(rows):
        n = len(rows)
        k = sum(row.get("outcome") == "success" for row in rows)
        reported = [row for row in rows if all(type(row.get(key)) is int and row[key] >= 0
                    for key in ("z_floor_triggers", "z_floor_checks", "z_floor_failures"))]
        return {"successes": k, "attempts": n, "rate": k / n if n else None,
                "wilson95": wilson(k, n),
                "z_floor_triggers": sum(row["z_floor_triggers"] for row in reported),
                "z_floor_checks": sum(row["z_floor_checks"] for row in reported),
                "z_floor_failures": sum(row["z_floor_failures"] for row in reported),
                "z_floor_reporting_trials": len(reported), "z_floor_missing_trials": n - len(reported),
                "outcomes": dict(Counter(row.get("outcome") or "incomplete" for row in rows)),
                **aggregate_metrics(rows, wilson)}

    def tables(rows):
        return {condition: {arm: aggregate([row for row in rows if row["arm"] == arm
                                           and (condition == "pooled" or row["condition"] == condition)])
                            for arm in ("S", "SG")} for condition in (*CONDITIONS, "pooled")}

    groups = defaultdict(lambda: defaultdict(list))
    for row in formal:
        key = (row["run_id"], row["condition"], str(row["placement"]), row["seed"], str(row.get("pair_id", "0")))
        groups[key][row["arm"]].append(row)
    paired = {"SG_only_success": [], "S_only_success": [], "both_success": [], "both_failed": [], "unpaired": []}
    for key, arms in groups.items():
        entry = dict(zip(("run_id", "condition", "placement", "seed", "pair_id"), key))
        if any(len(arms[arm]) != 1 for arm in ("S", "SG")) or any(
                row.get("outcome") is None for rows in arms.values() for row in rows):
            paired["unpaired"].append(entry)
            continue
        s, sg = (arms[arm][0]["outcome"] == "success" for arm in ("S", "SG"))
        category = "both_success" if s and sg else "S_only_success" if s else "SG_only_success" if sg else "both_failed"
        paired[category].append(entry)
    result = {"attempts": len(formal), "dry_runs_excluded": sum(row["dry_run"] for row in records),
              "practice_runs_excluded": sum(not row["dry_run"] and bool(row.get("practice_only")) for row in records),
              "seeds": sorted({row["seed"] for row in formal}), "tables": tables(formal),
              "by_seed": {str(seed): tables([row for row in formal if row["seed"] == seed])
                          for seed in sorted({row["seed"] for row in formal})},
              "paired": paired,
              "denominator": "all attempted live trials, including initialization failures and incomplete logs",
              "obstacle_crossing_definition": "lifted and carried beyond the obstacle without contact; independent of final placement",
              "obstacle_crossing_denominator": "all low/high live attempts; none is not applicable; rate/CI withheld while any annotation is unknown"}
    if plan:
        if len({row["run_id"] for row in formal}) > 1:
            raise ValueError("Check one evaluation run against a plan at a time")
        actual = {row["trial_id"]: row for row in formal}
        expected = {row["trial_id"]: row for row in plan["trials"]}
        mismatches = []
        for identity in actual.keys() & expected.keys():
            for key in ("arm", "seed", "condition", "placement", "pair_id"):
                if str(actual[identity].get(key)) != str(expected[identity][key]):
                    mismatches.append({"trial_id": identity, "field": key})
        result["plan_check"] = {"missing": sorted(expected.keys() - actual.keys()),
                                "extra": sorted(actual.keys() - expected.keys()), "mismatches": mismatches}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="evaluation run directory")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--make-plan", type=Path, help="JSON mapping none/low/high to five placement IDs")
    parser.add_argument("--training-episodes", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.make_plan:
        if not args.training_episodes:
            parser.error("--make-plan requires --training-episodes")
        if args.out.exists():
            parser.error("Frozen plan already exists; choose a new path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, make_plan(read_json(args.make_plan), read_json(args.training_episodes), args.seed))
        return
    if not args.root or not args.root.is_dir():
        parser.error("Provide an existing --root")
    records = [load_trial_record(path) for path in sorted(args.root.rglob("trial.json"))]
    result = summarize(records, read_json(args.plan) if args.plan else None)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", result)
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        floor_fields = ["z_floor_triggers", "z_floor_checks", "z_floor_failures", "z_floor_reporting_trials", "z_floor_missing_trials"]
        crossing_fields = ["obstacle_crossing_successes", "obstacle_crossing_failures", "obstacle_crossing_attempts",
                           "obstacle_crossing_unknown", "obstacle_crossing_not_applicable", "obstacle_crossing_rate"]
        writer.writerow(["condition", "arm", "successes", "attempts", "rate", "wilson95_low", "wilson95_high", *floor_fields,
                         *crossing_fields, "obstacle_crossing_wilson95_low", "obstacle_crossing_wilson95_high"])
        for condition, arms in result["tables"].items():
            for arm, values in arms.items():
                writer.writerow([condition, arm, values["successes"], values["attempts"], values["rate"], *values["wilson95"],
                                 *(values[key] for key in floor_fields), *(values[key] for key in crossing_fields),
                                 *values["obstacle_crossing_wilson95"]])
    with (args.out / "failure_stages.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "arm", "failure_stage", "attempts"])
        for condition, arms in result["tables"].items():
            for arm, values in arms.items():
                for stage, count in values["failure_stages"].items():
                    writer.writerow([condition, arm, stage, count])
    with (args.out / "outcomes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "arm", "outcome", "attempts"])
        for condition, arms in result["tables"].items():
            for arm, values in arms.items():
                for outcome, count in values["outcomes"].items():
                    writer.writerow([condition, arm, outcome, count])
    with (args.out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category", "run_id", "condition", "placement", "seed", "pair_id"])
        writer.writeheader()
        for category, pairs in result["paired"].items():
            for pair in pairs:
                writer.writerow({"category": category, **pair})
    print(f"Summarized {result['attempts']} live attempts; excluded {result['dry_runs_excluded']} dry runs "
          f"and {result['practice_runs_excluded']} practice-only runs")


if __name__ == "__main__":
    main()
