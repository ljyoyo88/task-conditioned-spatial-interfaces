"""Collection contract: splits, perturbation strata, the 12 cells per family and coverage accounting."""
from __future__ import annotations

from itertools import product

from ..common import ContractError


SPLITS = ("train", "validation", "test", "validation_donor", "test_donor")


STRATA = tuple("".join(s) for s in product("-+", repeat=3))


def validate(c):
    if c["schema"] != 1 or c["name"] != "bounded_portal_collection_v1":
        raise ContractError("Unexpected collection contract")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**32:
        raise ContractError("Collection seed must be uint32")
    if set(c["splits"]) != set(SPLITS):
        raise ContractError("Recipient and separate donor splits are required")
    if any(type(n) is not int or n <= 0 or n % len(STRATA) for n in c["splits"].values()):
        raise ContractError("Every split must have a positive equal quota across eight strata")
    p = c["candidate_pool"]
    if p["stratum_axes"] != ["translation_x_sign", "translation_y_sign", "basket_local_y_sign"]:
        raise ContractError("Unexpected perturbation strata")
    for key in ("batch_size", "max_batches", "proposals_per_stratum_per_batch"):
        if type(p[key]) is not int or p[key] <= 0:
            raise ContractError("Invalid candidate budget")
    if p["batch_size"] != len(STRATA) * p["proposals_per_stratum_per_batch"]:
        raise ContractError("Candidate batches must balance all strata")
    if p["batch_size"] * p["max_batches"] < sum(c["splits"].values()):
        raise ContractError("Proposal cap cannot supply the selected pool even without rejection")
    if (p["teacher_success_filter"] is not False or p["hidden_internal_resampling"] is not False
            or p["expansion_information"] != ["construction_validity", "duplicate_groups", "stratum"]):
        raise ContractError("Admission and expansion cannot depend on teacher outcomes")
    fixed_rules = [
        (p, "expand_when", "fewer_than_required_eligible_distinct_groups_in_any_stratum"),
        (p, "incomplete_pool_action", "retain_all_records_and_stop_without_shrinking_counts"),
        (c["grouping"], "components", "transitive_closure_before_selection_and_split_assignment"),
        (c["grouping"], "extra_valid_members", "retained_as_unselected_reserve_never_teacher_failure_replacements"),
        (c["coverage"], "stop_after", "first_v2_clean_success_or_three_completed_attempts"),
        (c["coverage"], "positive_selection", "earliest_qualifying_attempt"),
        (c["coverage"], "missing_cells", "retained_coverage_deficit_blocks_balanced_dataset_freeze"),
        (c["cost_accounting"], "limit_response", "pause_collection_keep_families_and_attempts_no_silent_downsampling"),
    ]
    if any(section[key] != expected for section, key, expected in fixed_rules):
        raise ContractError("Selection, retry or deficit policy changed; declare a new contract version")
    cv = c["coverage"]
    if (cv["assignments"] != [0, 1] or cv["conditions"] != ["clear", "left_opening", "right_opening"]
            or cv["targets"] != ["alphabet_soup_1", "cream_cheese_1"]):
        raise ContractError("Every selected family must retain all twelve cells")
    if (cv["training_positive_quota_per_cell"] != 1 or cv["attempts_per_training_cell"] != 3
            or cv["attempt_order"] != [{"attempt": i, "grasp_z_delta_m": d}
                                       for i, d in enumerate((0., -.002, .002))]):
        raise ContractError("v1 has one positive per cell and three explicit deterministic recipes")
    if (cv["validation_demonstration_quota_per_cell"] != 0 or cv["test_demonstration_quota_per_cell"] != 0
            or cv["final_test_controller_tuning"] is not False):
        raise ContractError("Evaluation family eligibility cannot require teacher demonstrations")
    if (cv["family_positive_selection_is_separate_from_admission"] is not True
            or cv["extra_correction_attempts_authorized_by_this_version"] != 0):
        raise ContractError("Missing coverage cannot trigger undeclared replacements or retries")
    donor = c["geometry_donors"]
    if donor["success_required"] is not False or donor["attempts_per_cell"] != 1 or donor["RGB_required"] is not False:
        raise ContractError("Donor snapshots include unsuccessful nominal attempts without a success quota")
    if (donor["training_source"] != "training_families_only_other_family_than_recipient"
            or donor["validation_source"] != "validation_donor_split_only"
            or donor["test_source"] != "test_donor_split_only"):
        raise ContractError("Donor pools cannot cross their declared split boundaries")
    if c["geometric_challenge_diagnostic"]["admission_filter"] is not False:
        raise ContractError("Challenge summaries cannot become an outcome selection filter")
    if c["grouping"]["split_order"] != list(SPLITS) or c["grouping"]["near_duplicate_max_object_xy_distance_m"] != .005:
        raise ContractError("Unexpected split/grouping rule")
    for key in ("local_incremental_storage_cap_bytes", "minimum_free_disk_bytes"):
        if type(c["cost_accounting"][key]) is not int or c["cost_accounting"][key] <= 0:
            raise ContractError("Invalid storage bound")
    for key in ("training_arms", "training_seeds", "evaluation_noise_replicates", "policy_horizon_for_budget_steps"):
        if type(c["cost_accounting"][key]) is not int or c["cost_accounting"][key] <= 0:
            raise ContractError("Invalid comparison cost multiplier")
    return c


def cells(c):
    validate(c)
    cv = c["coverage"]
    return [{"assignment": a, "condition": g, "target": t}
            for a, g, t in product(cv["assignments"], cv["conditions"], cv["targets"])]


def quota_ledger(c, selected_training_ids):
    """Keep every selected cell in the denominator, including zero-attempt cells."""
    if len(selected_training_ids) != len(set(selected_training_ids)):
        raise ContractError("Duplicate selected family IDs")
    if any(not isinstance(family, str) or not family for family in selected_training_ids):
        raise ContractError("Family IDs must be nonempty strings")
    return [{"family": family, **cell, "required_positives": c["coverage"]["training_positive_quota_per_cell"]}
            for family in sorted(selected_training_ids) for cell in cells(c)]


def summarize_coverage(c, selected_training_ids, attempts):
    ledger = quota_ledger(c, selected_training_ids)
    key = lambda r: (r["family"], r["assignment"], r["condition"], r["target"])
    indexed = {key(row): {**row, "attempts": [], "selected_attempt": None} for row in ledger}
    for row in attempts:
        if key(row) not in indexed:
            raise ContractError("Attempt is outside the locked family/cell pool")
        if type(row["attempt"]) is not int or not 0 <= row["attempt"] < c["coverage"]["attempts_per_training_cell"]:
            raise ContractError("Attempt exceeds the declared retry budget")
        if type(row["v2_clean_success"]) is not bool:
            raise ContractError("Scorer outcome must be an explicit boolean")
        indexed[key(row)]["attempts"].append(row)
    for row in indexed.values():
        ordered = sorted(row["attempts"], key=lambda r: r["attempt"])
        numbers = [r["attempt"] for r in ordered]
        if numbers != list(range(len(numbers))):
            raise ContractError("Retries must be consecutive without duplicate attempts")
        successes = [r["attempt"] for r in ordered if r["v2_clean_success"]]
        if successes:
            row["selected_attempt"] = successes[0]
            if numbers[-1] != successes[0]:
                raise ContractError("Collection continued after its declared first-success stopping point")
        row["attempts"] = ordered
        row["deficit"] = int(row["selected_attempt"] is None)
    deficits = [r for r in indexed.values() if r["deficit"]]
    expected_families = c["splits"]["train"]
    return {"selected_families": len(selected_training_ids), "required_families": expected_families,
            "required_cells": len(ledger), "positive_cells": len(ledger) - len(deficits),
            "deficit_cells": len(deficits), "cells": list(indexed.values()),
            "coverage_complete": len(selected_training_ids) == expected_families and not deficits,
            "interpretation": "coverage only; scoring/replay/preprocessing checks still required for freeze"}
