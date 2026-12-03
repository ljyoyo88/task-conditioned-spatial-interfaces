"""Operator annotations of obstacle traversal and failure stage; no hardware access."""
import argparse
from pathlib import Path
import time

from .io_utils import read_json, write_json

FAILURE_STAGES = ("grasp", "transport", "obstacle_crossing", "placement", "initialization", "none", "unknown")


def initial_metrics(condition):
    return {"obstacle_crossing_applicable": condition in ("low", "high"),
            "obstacle_crossing_success": None, "failure_stage": "unknown",
            "secondary_metrics_status": "pending", "secondary_metrics_source": None,
            "secondary_metrics_recorded_at_unix_s": None}


def initialization_failure_metrics(condition):
    return {**initial_metrics(condition), "failure_stage": "initialization",
            "obstacle_crossing_success": False if condition in ("low", "high") else None,
            "secondary_metrics_status": "complete", "secondary_metrics_source": "initialization_failure",
            "secondary_metrics_recorded_at_unix_s": time.time()}


def validate_metrics(row):
    applicable = row["condition"] in ("low", "high")
    if "obstacle_crossing_applicable" in row and (
            type(row["obstacle_crossing_applicable"]) is not bool
            or row["obstacle_crossing_applicable"] != applicable):
        raise ValueError("obstacle_crossing_applicable disagrees with condition")
    crossing = row.get("obstacle_crossing_success")
    if crossing is not None and type(crossing) is not bool:
        raise ValueError("obstacle_crossing_success must be true, false or null")
    if not applicable and crossing is not None:
        raise ValueError("none condition has no obstacle crossing; use null")
    stage = row.get("failure_stage")
    if stage is not None and stage not in FAILURE_STAGES:
        raise ValueError(f"Unknown failure_stage: {stage}")


def annotate_trial(row, path, *, prompt=None, emit=print):
    """Called only after shutdown. Persist each answer, including on EOF/Ctrl-C."""
    prompt = input if prompt is None else prompt
    for key, value in initial_metrics(row["condition"]).items():
        row.setdefault(key, value)
    if row.get("outcome") in ("initialization_failed", "perception_failed"):
        row.update(initialization_failure_metrics(row["condition"]))
        write_json(path, row)
        return row
    row.update(secondary_metrics_status="pending", secondary_metrics_source="operator")
    row.pop("secondary_metrics_error", None)
    write_json(path, row)

    def save():
        row["secondary_metrics_recorded_at_unix_s"] = time.time()
        write_json(path, row)

    try:
        if row["obstacle_crossing_applicable"]:
            while True:
                answer = prompt("Obstacle crossing: lifted and carried beyond the obstacle without contact "
                                "(placement may fail) [y/n/u=unknown]: ").strip().lower()
                if answer in ("y", "n", "u"):
                    row["obstacle_crossing_success"] = {"y": True, "n": False, "u": None}[answer]
                    save()
                    break
        else:
            row["obstacle_crossing_success"] = None
        if row.get("outcome") == "success":
            row["failure_stage"] = "none"
        else:
            choices = ("grasp", "transport", "obstacle_crossing", "placement", "unknown")
            while True:
                stage = prompt("Failure stage [" + "/".join(choices) + "]: ").strip().lower()
                if stage in choices:
                    row["failure_stage"] = stage
                    break
        validate_metrics(row)
        row["secondary_metrics_status"] = "complete"
        save()
    except (EOFError, KeyboardInterrupt) as exc:
        row.update(secondary_metrics_status="interrupted", secondary_metrics_error=type(exc).__name__)
        save()
        emit("Secondary annotation interrupted; saved answers retained, unanswered fields remain unknown. "
             "Resume with: python -m real_bc.trial_metrics --trial " + str(path))
    return row


def aggregate_metrics(rows, wilson):
    eligible = [row for row in rows if row["condition"] in ("low", "high")]
    successes = sum(row.get("obstacle_crossing_success") is True for row in eligible)
    failures = sum(row.get("obstacle_crossing_success") is False for row in eligible)
    n = len(eligible)
    unknown = n - successes - failures
    stages = {}
    for row in rows:
        stage = row.get("failure_stage") or "unknown"
        stages[stage] = stages.get(stage, 0) + 1
    return {"obstacle_crossing_successes": successes, "obstacle_crossing_failures": failures,
            "obstacle_crossing_attempts": n, "obstacle_crossing_unknown": unknown,
            "obstacle_crossing_not_applicable": len(rows) - n,
            # Do not drop missing annotations from the denominator or count them
            # as observed failures. Only emit a rate when all eligible attempts
            # have been scored. Legacy outcome alone never implies crossing.
            "obstacle_crossing_rate": successes / n if n and not unknown else None,
            "obstacle_crossing_wilson95": wilson(successes, n) if not unknown else [None, None],
            "failure_stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True, help="existing trial.json to annotate without hardware")
    args = parser.parse_args()
    row = read_json(args.trial)
    if row.get("status") not in ("complete", "awaiting_outcome") or row.get("outcome") is None:
        parser.error("Only annotate a stopped trial with a recorded outcome")
    annotate_trial(row, args.trial)


if __name__ == "__main__":
    main()
