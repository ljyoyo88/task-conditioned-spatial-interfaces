"""Object inventory, prompts and the single LIBERO scene definition shared by every layout."""
from __future__ import annotations


CANDIDATES = ("alphabet_soup_1", "cream_cheese_1")


OBSTACLES = ("milk_1", "salad_dressing_1")


BASKET = "basket_1"


DESTINATION = "basket_1_contain_region"


OBJECTS = (*CANDIDATES, BASKET, *OBSTACLES)


PROMPTS = {
    "alphabet_soup_1": "pick up the alphabet soup and place it in the basket",
    "cream_cheese_1": "pick up the cream cheese and place it in the basket",
}


def scene_bddl():
    """One physics scene shared by ALL instructions and variants.

    Regions only bootstrap a valid native reset. Requested XY poses are applied
    by the materializer. Native soup goal is kept solely as a predicate control.
    """
    initial = {CANDIDATES[0]: (-0.15, -0.20), CANDIDATES[1]: (0.15, -0.20),
               BASKET: (0.0, 0.25), OBSTACLES[0]: (-0.30, 0.07), OBSTACLES[1]: (0.30, 0.07)}
    regions = []
    for n, (x, y) in initial.items():
        regions.append(f"    ({n}_spawn (:target floor) (:ranges (({x-.002:.6f} {y-.002:.6f} {x+.002:.6f} {y+.002:.6f}))))")
    objects = "\n".join(f"    {n} - {n.removesuffix('_1')}" for n in OBJECTS)
    init = "\n".join(f"    (On {n} floor_{n}_spawn)" for n in OBJECTS)
    return ("(define (problem LIBERO_Floor_Manipulation)\n  (:domain robosuite)\n"
            "  (:language pick up the alphabet soup and place it in the basket)\n  (:regions\n" +
            "\n".join(regions) + "\n    (contain_region (:target basket_1))\n  )\n"
            "  (:fixtures floor - floor)\n  (:objects\n" + objects + "\n  )\n"
            "  (:obj_of_interest alphabet_soup_1 cream_cheese_1 basket_1)\n  (:init\n" + init +
            "\n  )\n  (:goal (And (In alphabet_soup_1 basket_1_contain_region)))\n)\n")
