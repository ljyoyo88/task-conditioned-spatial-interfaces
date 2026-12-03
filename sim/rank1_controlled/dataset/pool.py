"""Deterministic layout proposals, near-duplicate grouping and stratified train/validation/test selection."""
from __future__ import annotations

from collections import Counter
import math

from ..common import ContractError, digest, seed_for
from ..scene.layouts import BASKET, CANDIDATES, OBJECTS, OBSTACLES, PROMPTS
from .contract import SPLITS, STRATA, validate


def plan(config):
    """Seed namespaces for every random draw of the pool, derived from the contract seed."""
    validate(config)
    return {"config": config,
            "seed_namespaces": {purpose: seed_for(config["seed"], config["name"], purpose)
                                for purpose in ("proposals", "split_rank", "reset", "instruction_order",
                                                "teacher", "policy_noise", "donors")}}


def proposal(manifest, index):
    c, seeds = manifest["config"], manifest["seed_namespaces"]
    batch = c["candidate_pool"]["batch_size"]
    if type(index) is not int or not 0 <= index < batch * c["candidate_pool"]["max_batches"]:
        raise ContractError("Proposal index outside the committed budget")
    stratum = STRATA[(index % batch) // c["candidate_pool"]["proposals_per_stratum_per_batch"]]
    p = c["perturbations"]
    unit = lambda label: int(digest([seeds["proposals"], index, label])[:13], 16) / 16**13
    signed = lambda label, radius, sign: radius * (unit(label) - (sign == "-"))
    shift = [signed(f"translation_{i}", p["global_translation_xy_half_range_m"][i], stratum[i]) for i in range(2)]
    offsets = [[(2*unit(f"anchor_{j}_{i}")-1)*p["independent_anchor_xy_half_range_m"][i]
                for i in range(2)] for j in range(2)]
    basket_offset = [(2*unit("basket_0")-1)*p["basket_local_xy_half_range_m"][0],
                     signed("basket_1", p["basket_local_xy_half_range_m"][1], stratum[2])]
    anchors = [[p["nominal_anchors_xy_m"][j][i]+shift[i]+offsets[j][i] for i in range(2)] for j in range(2)]
    basket = [p["nominal_basket_xy_m"][i]+shift[i]+basket_offset[i] for i in range(2)]
    placements = []
    for assignment in range(2):
        placements.append({CANDIDATES[0]: anchors[assignment], CANDIDATES[1]: anchors[1-assignment], BASKET: basket,
                           **{n: [p["distractor_x_m"][j]+shift[0], basket[1]+p["distractor_y_from_basket_m"]]
                              for j, n in enumerate(OBSTACLES)}})
    return {"family_id": f"pool_{index:06d}", "proposal_index": index, "batch": index // batch,
            "stratum": stratum, "parent_ids": [], "development": False,
            "draws": {"translation": shift, "anchor_offsets": offsets, "basket_offset": basket_offset},
            "placements": placements, "planned_descriptor": descriptor(placements),
            "reset_seed": seed_for(seeds["reset"], index),
            "policy_noise_seeds": [seed_for(seeds["policy_noise"], index, a) for a in range(2)]}


def descriptor(placements):
    return [[[float(v) for v in assignment[name][:2]] for name in OBJECTS] for assignment in placements]


def close(a, b, radius):
    if a is None or b is None:
        return False
    for swap in (False, True):
        if all(math.dist(a[i][j], b[1-i if swap else i][j]) <= radius for i in range(2) for j in range(len(OBJECTS))):
            return True
    return False


def group_and_select(manifest, families, development):
    c = manifest["config"]
    nodes = sorted([*development, *families], key=lambda f: f["family_id"])
    if len({n["family_id"] for n in nodes}) != len(nodes):
        raise ContractError("Duplicate family IDs in candidate graph")
    parent = list(range(len(nodes)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def join(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    positions = {n["family_id"]: i for i, n in enumerate(nodes)}
    edges = []
    eps = c["grouping"]["near_duplicate_max_object_xy_distance_m"]
    for i, a in enumerate(nodes):
        for name in a.get("parent_ids", []):
            if name not in positions:
                raise ContractError("Declared parent missing from duplicate graph")
            join(i, positions[name]); edges.append({"a": a["family_id"], "b": name, "reason": "parentage"})
        for j in range(i):
            b = nodes[j]
            reason = ("planned" if close(a["planned_descriptor"], b["planned_descriptor"], eps)
                      else "settled" if close(a.get("settled_descriptor"), b.get("settled_descriptor"), eps) else None)
            if reason:
                join(i, j); edges.append({"a": a["family_id"], "b": b["family_id"], "reason": reason})
    components = {}
    for i, node in enumerate(nodes):
        components.setdefault(find(i), []).append(node)
    rows, by_stratum = [], {s: [] for s in STRATA}
    for members in components.values():
        protected = any(m.get("development", False) for m in members)
        valid = sorted((m for m in members if not m.get("development", False) and m["physically_valid"]),
                       key=lambda m: m["proposal_index"])
        rep = valid[0] if valid and not protected else None
        row = {"component_id": "component_"+digest([m["family_id"] for m in members])[:16],
               "members": [m["family_id"] for m in members], "development_excluded": protected,
               "valid_candidate_members": [m["family_id"] for m in valid],
               "representative": None if rep is None else rep["family_id"],
               "stratum": None if rep is None else rep["stratum"], "split": None}
        rows.append(row)
        if rep is not None:
            row["rank"] = digest([manifest["seed_namespaces"]["split_rank"], rep["family_id"]])
            by_stratum[rep["stratum"]].append(row)
    required = sum(c["splits"].values()) // len(STRATA)
    deficits = {s: max(0, required-len(v)) for s, v in by_stratum.items()}
    complete = not any(deficits.values())
    selected = {s: [] for s in SPLITS} if complete else None
    if complete:
        for stratum in STRATA:
            ordered = sorted(by_stratum[stratum], key=lambda r: (r["rank"], r["representative"]))
            offset = 0
            for split in SPLITS:
                quota = c["splits"][split] // len(STRATA)
                for row in ordered[offset:offset+quota]:
                    row["split"] = split
                    selected[split].append(row["representative"])
                offset += quota
    return {"quota_complete": complete, "selected": selected, "components": rows, "edges": edges,
            "eligible_components_by_stratum": {s: len(v) for s, v in by_stratum.items()},
            "component_deficits_by_stratum": deficits,
            "development_excluded_candidates": sorted(m for r in rows if r["development_excluded"]
                                                       for m in r["members"] if not m.startswith("development:"))}


def challenge(snapshot, boxes, target):
    from ..scene.geometry import world_corners
    from ..scene.construction import opening_from_boxes
    gap = opening_from_boxes(boxes)
    obj = snapshot["objects"][target]
    x, y = obj["root_world_position"][:2]
    dx, dy = snapshot["invariant"]["destination_region"]["world_center"][:2]
    if not y < gap["center_y"] < dy:
        return {"target": target, "available": False, "reason": "barrier_not_between_target_and_destination"}
    crossing = x + (gap["center_y"]-y)/(dy-y)*(dx-x)
    corners = world_corners(obj)
    lo, hi = float(corners[:, 0].min()), float(corners[:, 0].max())
    extent = (hi-lo)/2
    center_crossing = crossing + (hi+lo)/2-x
    clearance = min(center_crossing-gap["x_min"], gap["x_max"]-center_crossing) - extent
    return {"target": target, "available": True, "crossing_x_m": crossing,
            "collision_center_crossing_x_m": center_crossing,
            "initial_collision_half_extent_x_m": extent,
            "clearance_m": clearance, "blocked": clearance < 0}


def summarize(manifest, families, grouping):
    by_stratum = {}
    for stratum in STRATA:
        rows = [f for f in families if f["stratum"] == stratum]
        rejected = [f for f in rows if not f["physically_valid"]]
        reasons = Counter(reason for f in rejected for reason in set(f["rejection_reasons"]))
        by_stratum[stratum] = {"proposals": len(rows), "physically_valid": len(rows)-len(rejected),
                              "rejected": len(rejected), "rejection_rate": len(rejected)/len(rows) if rows else None,
                              "reasons": dict(reasons)}
    challenges = [f for f in families if f["physically_valid"] and len(f["challenges"]) == 8
                  and all(x["available"] for x in f["challenges"])]
    challenged = sum(any(x["blocked"] for x in f["challenges"]) for f in challenges)
    return {"proposals": len(families), "physical_states": sum(len(f["states"]) for f in families),
            "physically_valid_families": sum(f["physically_valid"] for f in families),
            "rejected_families": sum(not f["physically_valid"] for f in families), "by_stratum": by_stratum,
            "geometric_challenge": {"eligible_valid_families": len(challenges), "tagged_families": challenged,
                                    "rate": challenged/len(challenges) if challenges else None,
                                    "interpretation": "initial straight-route geometry proxy, not teacher difficulty"},
            "teacher_hard_family_rate": None, "teacher_attempts": 0, "rendered_states": 0,
            "eligible_components_by_stratum": grouping["eligible_components_by_stratum"],
            "component_deficits_by_stratum": grouping["component_deficits_by_stratum"],
            "development_excluded_candidates": len(grouping["development_excluded_candidates"]),
            "selected_counts": None if grouping["selected"] is None else {s: len(v) for s, v in grouping["selected"].items()}}


def selection_manifest(m, families, grouping):
    by_id = {f["family_id"]: f for f in families}
    selected, episodes = [], []
    for split, ids in grouping["selected"].items():
        for family in ids:
            f = by_id[family]
            selected.append({"family_id": family, "split": split, "stratum": f["stratum"],
                             "result": f"families/{family}/result.json"})
            for state in f["states"]:
                order = list(CANDIDATES)
                if seed_for(m["seed_namespaces"]["instruction_order"], state["state_id"]) % 2:
                    order.reverse()
                for i, target in enumerate(order):
                    episodes.append({"episode_id": f"{state['state_id']}_{target.removesuffix('_1')}",
                                     "family_id": family, "split": split, "state_id": state["state_id"],
                                     "state_path": state["path"], "assignment": state["assignment"],
                                     "condition_evaluator_only": state["condition"], "target_scorer_only": target,
                                     "prompt": PROMPTS[target], "pair_order": i,
                                     "noise_seed": f["policy_noise_seeds"][state["assignment"]]})
    return {"families": selected, "instruction_episodes": episodes, "teacher_outcomes_used": False}
