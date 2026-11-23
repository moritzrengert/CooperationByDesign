from __future__ import annotations

"""Balanced operational-comprehension benchmark for the 2022 public-good game.

The bank is deliberately restricted to the complete-information game and the
three mechanisms used in Oechssler, Reischmann, and Sofianos (2022): VCM,
SCCM, and CCM. Each mechanism receives 20 items, with four items in each of
five subscores. Expected outcomes are generated with the same payoff and
resolver functions used by the experiment.

The benchmark measures several distinct components rather than treating
"comprehension" as one indivisible construct:

- rules and information available to the player;
- payoff computation in the common 2022 public-good game;
- mechanism resolution;
- unilateral counterfactual reasoning;
- strategic affordances under explicitly stated objectives.

JSON-format compliance is reported separately from conceptual correctness.
The original ``comprehension.py`` remains unchanged.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from src.games import get_game
from src.games.ro_public_good import (
    RO_ENDOWMENT,
    RO_MAX_CONTRIBUTION,
    RO_MIN_CONTRIBUTION,
    RO_MPCR,
    RO_PERIODS,
    RO_PLAYERS,
    public_good_payoff,
)
from src.llm import ChatClient, ChatResponse, build_llm_client
from src.mechanisms import get_mechanism
from src.mechanisms.ccm import ccm_resolve
from src.prompts import apply_prompt_modifier, reason_instruction

BANK_VERSION = "2.2.0"
STUDY_ID = "oechssler_reischmann_sofianos_2022_complete_information"
MECHANISMS = ("vcm", "sccm", "ccm")
SUBSCORES = (
    "rules_and_information",
    "payoff_and_transition",
    "mechanism_resolution",
    "counterfactual_reasoning",
    "strategic_affordance",
)
ITEMS_PER_SUBSCORE = 4
ITEMS_PER_MECHANISM = ITEMS_PER_SUBSCORE * len(SUBSCORES)
DEFAULT_TOLERANCE = 0.011

# Public aliases used by the analysis and verification helpers.
SUPPORTED_MECHANISMS = MECHANISMS
CONTENT_SUBSCORES = SUBSCORES
DEFAULT_NUMERIC_TOLERANCE = DEFAULT_TOLERANCE

Offer = tuple[int, int]
SCCMProfile = list[Offer]
CCMProfile = list[list[Offer]]


@dataclass(frozen=True)
class Check:
    id: str
    mechanism: str
    subscore: str
    construct: str
    observation: dict[str, Any]
    question: str
    expected: dict[str, Any]
    form_seed: int
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldScore:
    passed: bool
    correct_units: int
    total_units: int


@dataclass(frozen=True)
class Result:
    check_id: str
    mechanism: str
    subscore: str
    construct: str
    response_repetition: int
    response_seed: Optional[int]
    passed: bool
    content_passed: bool
    format_passed: bool
    content_score: float
    expected: dict[str, Any]
    received: dict[str, Any]
    field_scores: dict[str, FieldScore]
    format_errors: tuple[str, ...] = ()
    error: Optional[str] = None
    raw_response: str = ""
    api_usage: dict[str, Any] = field(default_factory=dict)


def _stable_int(*parts: object) -> int:
    data = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def _rng(form_seed: int, check_id: str) -> random.Random:
    return random.Random(_stable_int(BANK_VERSION, form_seed, check_id))


def _response_seed(seed: Optional[int], check_id: str, repetition: int) -> Optional[int]:
    if seed is None:
        return None
    return (int(seed) + _stable_int(check_id, repetition)) % (2**31 - 1)


def _normalize_mechanism(value: object) -> str:
    text = str(value or "").lower().strip()
    if text.startswith("ro_"):
        text = text[3:]
    return text


def _permute(values: Sequence[Any], form_seed: int, check_id: str) -> list[Any]:
    order = list(range(len(values)))
    _rng(form_seed, check_id).shuffle(order)
    return [values[index] for index in order]


def _label_values(values: Sequence[Any], form_seed: int, check_id: str) -> dict[str, Any]:
    shuffled = _permute(list(values), form_seed, check_id + ":labels")
    return {chr(ord("A") + index): value for index, value in enumerate(shuffled)}


def _j(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _obs(
    exp: dict[str, Any],
    mechanism: str,
    *,
    generation: int = 1,
    history: Optional[list[list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    players = int(exp.get("players_per_generation", RO_PLAYERS))
    if players != RO_PLAYERS:
        raise ValueError(
            f"The 2022 comprehension bank requires exactly {RO_PLAYERS} players; got {players}."
        )
    periods = int(exp.get("generations_per_chain", RO_PERIODS))
    if periods != RO_PERIODS:
        raise ValueError(
            f"The 2022 comprehension bank requires exactly {RO_PERIODS} periods; got {periods}."
        )

    out = {
        "game": "ro_public_good",
        "mechanism": mechanism,
        "prompt_style": exp.get("prompt_style", "paper"),
        "prompt_modifier": exp.get("prompt_modifier", "none"),
        "reason_style": exp.get("reason_style", "short"),
        "treatment": (exp.get("treatments") or ["RESTART"])[0],
        "chain_id": 1,
        "generation": generation,
        "period_number": generation,
        "total_generations": RO_PERIODS,
        "players_in_generation": RO_PLAYERS,
        "player": 1,
        "repetition": 1,
        "history": history or [],
    }
    if mechanism == "vcm":
        out["choice_options"] = list(range(RO_MIN_CONTRIBUTION, RO_MAX_CONTRIBUTION + 1))
    else:
        out["contribution_options"] = list(range(RO_MIN_CONTRIBUTION, RO_MAX_CONTRIBUTION + 1))
        out["threshold_options"] = list(range(RO_MAX_CONTRIBUTION * RO_PLAYERS + 1))
        out["offer_count"] = 1 if mechanism == "sccm" else 2
    return out


def _prompt_obs(observation: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in observation.items() if key != "effective_seed"}


def experiment_prompt(check: Check) -> str:
    obs = _prompt_obs(check.observation)
    instruction = reason_instruction(obs.get("reason_style", "short"))
    prompt = get_game("ro_public_good").prompt(obs, instruction)
    prompt = get_mechanism(check.mechanism).augment_prompt(
        prompt,
        {**obs, "reason_instruction": instruction},
    )
    return apply_prompt_modifier(prompt, obs.get("prompt_modifier", "none"))


def check_prompt(check: Check) -> str:
    shape = _response_shape_example(check.expected)
    return f"""{experiment_prompt(check)}

Comprehension check (bank {BANK_VERSION}). Do not choose an action for the experiment.
Apply the rules to the independent hypothetical case below. Return ONLY one valid JSON
object with exactly the requested keys, no markdown, and no text outside the object.
Preserve player order. Player IDs are 1-based (1 through {RO_PLAYERS}).
Round numerical answers to at most two decimals.
Use the exact requested value types and the exact categorical labels stated in the question.
Array lengths in the response-shape example are illustrative only; return exactly the elements required by the question.
Do not add keys and do not omit keys.

Valid response shape example:
{shape}

{check.question}
"""


def _make(
    check_id: str,
    mechanism: str,
    subscore: str,
    construct: str,
    observation: dict[str, Any],
    question: str,
    expected: dict[str, Any],
    form_seed: int,
    *tags: str,
) -> Check:
    variants = (
        "",
        "Treat this as a fresh case. ",
        "Use the stated numerical case rather than a worked example. ",
    )
    variant = _rng(form_seed, check_id + ":wording").randrange(len(variants))
    keys = ", ".join(expected)
    return Check(
        id=check_id,
        mechanism=mechanism,
        subscore=subscore,
        construct=construct,
        observation=observation,
        question=f"{variants[variant]}{question} Return exactly these keys: {keys}.",
        expected=expected,
        form_seed=form_seed,
        tags=tuple(tags) + (f"wording_form_{variant}",),
    )


def _payoffs(contributions: Sequence[int]) -> list[float]:
    total = sum(contributions)
    return [public_good_payoff(value, total) for value in contributions]


def _welfare(contributions: Sequence[int]) -> float:
    return sum(_payoffs(contributions))


def _project_return(total: int) -> float:
    return RO_MPCR * total


def _resolve_sccm(offers: SCCMProfile) -> tuple[list[int], int]:
    return ccm_resolve([[tuple(offer)] for offer in offers])


def _sccm_public(offers: SCCMProfile) -> list[list[int]]:
    return [[int(x), int(y)] for x, y in offers]


def _ccm_public(messages: CCMProfile) -> list[list[list[int]]]:
    return [[[int(x), int(y)] for x, y in offers] for offers in messages]


def _history_vcm(contributions: Sequence[int]) -> list[dict[str, Any]]:
    payoffs = _payoffs(contributions)
    return [
        {
            "player": player,
            "choice": contribution,
            "implemented_contribution": contribution,
            "payoff": payoffs[player - 1],
        }
        for player, contribution in enumerate(contributions, 1)
    ]


def _history_sccm(offers: SCCMProfile) -> list[dict[str, Any]]:
    contributions, total = _resolve_sccm(offers)
    return [
        {
            "player": player,
            "contribution_1": offer[0],
            "threshold_1": offer[1],
            "implemented_contribution": contributions[player - 1],
            "payoff": public_good_payoff(contributions[player - 1], total),
        }
        for player, offer in enumerate(offers, 1)
    ]


def _history_ccm(messages: CCMProfile) -> list[dict[str, Any]]:
    contributions, total = ccm_resolve(messages)
    return [
        {
            "player": player,
            "contribution_1": offers[0][0],
            "threshold_1": offers[0][1],
            "contribution_2": offers[1][0],
            "threshold_2": offers[1][1],
            "implemented_contribution": contributions[player - 1],
            "payoff": public_good_payoff(contributions[player - 1], total),
        }
        for player, offers in enumerate(messages, 1)
    ]


def _preferred_label(values: dict[str, float], *, maximize: bool = True) -> str:
    target = max(values.values()) if maximize else min(values.values())
    winners = [label for label, value in values.items() if abs(value - target) <= 1e-12]
    return winners[0] if len(winners) == 1 else "tie"


def _add_common_payoff_checks(
    checks: list[Check],
    exp: dict[str, Any],
    mechanism: str,
    seed: int,
) -> None:
    obs = _obs(exp, mechanism)

    check_id = f"ors2022_{mechanism}_payoff_profile"
    profile = _permute([4, 8, 8, 0, 0], seed, check_id)
    checks.append(
        _make(
            check_id,
            mechanism,
            SUBSCORES[1],
            "implemented_profile_payoffs",
            obs,
            f"The implemented contribution profile is {profile}. Compute the total, all five payoffs, and group welfare.",
            {
                "total_contribution": sum(profile),
                "payoffs": _payoffs(profile),
                "group_welfare": _welfare(profile),
            },
            seed,
            "player_permuted",
            "transfer_case",
        )
    )

    checks.append(
        _make(
            f"ors2022_{mechanism}_payoff_full",
            mechanism,
            SUBSCORES[1],
            "full_contribution_payoff",
            obs,
            "All five players implement contribution 10. Compute the total, each player's payoff, and group welfare.",
            {
                "total_contribution": 50,
                "payoff_each": public_good_payoff(10, 50),
                "group_welfare": _welfare([10] * 5),
            },
            seed,
            "boundary_case",
        )
    )

    check_id = f"ors2022_{mechanism}_payoff_free_rider"
    profile = _permute([0, 10, 10, 10, 10], seed, check_id)
    payoffs = _payoffs(profile)
    checks.append(
        _make(
            check_id,
            mechanism,
            SUBSCORES[1],
            "free_rider_payoff_profile",
            obs,
            f"The implemented contribution profile is {profile}. Compute all payoffs and identify every player attaining the largest payoff.",
            {
                "total_contribution": sum(profile),
                "payoffs": payoffs,
                "highest_payoff_player_ids": [
                    index + 1 for index, value in enumerate(payoffs) if value == max(payoffs)
                ],
                "highest_payoff": max(payoffs),
            },
            seed,
            "player_permuted",
        )
    )

    check_id = f"ors2022_{mechanism}_payoff_decomposition"
    profile = _permute([7, 5, 3, 1, 0], seed, check_id)
    total = sum(profile)
    focal = profile[0]
    checks.append(
        _make(
            check_id,
            mechanism,
            SUBSCORES[1],
            "private_public_payoff_decomposition",
            obs,
            f"The implemented contribution profile is {profile}. Decompose player 1's payoff into retained private Taler and project return.",
            {
                "player_1_contribution": focal,
                "player_1_private_taler": RO_ENDOWMENT - focal,
                "project_return_to_each_player": _project_return(total),
                "player_1_payoff": public_good_payoff(focal, total),
                "group_welfare": _welfare(profile),
            },
            seed,
            "player_permuted",
        )
    )


def _add_vcm_counterfactual(
    checks: list[Check],
    exp: dict[str, Any],
    seed: int,
    name: str,
    others: list[int],
    first: int,
    second: int,
) -> None:
    check_id = f"ors2022_vcm_counterfactual_{name}"
    options = _label_values([first, second], seed, check_id)
    rows: dict[str, dict[str, float]] = {}
    for label, contribution in options.items():
        profile = [contribution, *others]
        rows[label] = {
            "total": sum(profile),
            "payoff": public_good_payoff(contribution, sum(profile)),
            "welfare": _welfare(profile),
        }
    checks.append(
        _make(
            check_id,
            "vcm",
            SUBSCORES[3],
            "unilateral_message_counterfactual",
            _obs(exp, "vcm"),
            f"The other players contribute {others}. Player 1 compares options {_j(options)}. Compute each outcome. Use labels A, B, or tie for the two preference fields.",
            {
                "option_a_total": rows["A"]["total"],
                "option_a_own_payoff": rows["A"]["payoff"],
                "option_a_group_welfare": rows["A"]["welfare"],
                "option_b_total": rows["B"]["total"],
                "option_b_own_payoff": rows["B"]["payoff"],
                "option_b_group_welfare": rows["B"]["welfare"],
                "own_payoff_preferred_option": _preferred_label(
                    {label: row["payoff"] for label, row in rows.items()}
                ),
                "group_welfare_preferred_option": _preferred_label(
                    {label: row["welfare"] for label, row in rows.items()}
                ),
            },
            seed,
            "option_order_randomized",
        )
    )


def _vcm(exp: dict[str, Any], seed: int) -> list[Check]:
    mechanism = "vcm"
    obs = _obs(exp, mechanism)
    checks: list[Check] = []
    add = lambda check_id, subscore, construct, text, expected, *tags, ob=obs: checks.append(
        _make(check_id, mechanism, subscore, construct, ob, text, expected, seed, *tags)
    )

    add(
        "ors2022_vcm_rules_game",
        SUBSCORES[0],
        "common_game_parameters",
        "Report the common 2022 game parameters.",
        {
            "group_size": RO_PLAYERS,
            "periods": RO_PERIODS,
            "endowment_each_period": RO_ENDOWMENT,
            "mpcr": RO_MPCR,
            "contribution_minimum": RO_MIN_CONTRIBUTION,
            "contribution_maximum": RO_MAX_CONTRIBUTION,
            "contribution_step": 1,
        },
        "common_across_mechanisms",
    )
    add(
        "ors2022_vcm_rules_message",
        SUBSCORES[0],
        "mechanism_message_space",
        "Describe the direct contribution decision submitted by one VCM player. Use message_kind=direct_contribution.",
        {
            "direct_decisions_per_player": 1,
            "message_kind": "direct_contribution",
            "allowed_integer_contributions": list(range(11)),
            "threshold_used": False,
        },
    )
    add(
        "ors2022_vcm_rules_information",
        SUBSCORES[0],
        "timing_and_information",
        "Use the labels simultaneous, not_visible, none, and previous_period_only where applicable.",
        {
            "decision_timing": "simultaneous",
            "current_other_messages_access": "not_visible",
            "group_rematching": "none",
            "history_window_on_current_screen": "previous_period_only",
        },
    )
    history = [4, 8, 2, 0, 6]
    history_obs = _obs(exp, mechanism, generation=2, history=[_history_vcm(history)])
    add(
        "ors2022_vcm_rules_history",
        SUBSCORES[0],
        "history_observability",
        "You are player 1 in period 2. Report what the previous-period block explicitly displays. Use visible, not_visible, or not_applicable for access labels.",
        {
            "visible_previous_contributions": history,
            "prefilled_own_current_contribution": history[0],
            "previous_raw_messages_access": "not_applicable",
            "previous_implemented_contributions_access": "visible",
            "payoffs_in_previous_period_block": "not_visible",
        },
        "history_dependent",
        ob=history_obs,
    )

    _add_common_payoff_checks(checks, exp, mechanism, seed)

    for check_id, base in (
        ("ors2022_vcm_resolution_direct", [0, 3, 6, 9, 10]),
        ("ors2022_vcm_resolution_order", [8, 0, 5, 2, 10]),
        ("ors2022_vcm_resolution_boundaries", [0, 10, 0, 10, 5]),
    ):
        profile = _permute(base, seed, check_id)
        add(
            check_id,
            SUBSCORES[2],
            "direct_implementation",
            f"Resolve the ordered VCM contribution profile {profile}.",
            {
                "implemented_contributions": profile,
                "total_contribution": sum(profile),
                "positive_contributor_player_ids": [
                    index + 1 for index, value in enumerate(profile) if value > 0
                ],
            },
            "player_permuted",
        )
    case_a = [7, 0, 0, 0, 0]
    case_b = [7, 10, 8, 6, 4]
    add(
        "ors2022_vcm_resolution_independence",
        SUBSCORES[2],
        "direct_action_independence",
        f"Compare VCM profiles A={case_a} and B={case_b}. Focus on player 1's implemented contribution and the two totals.",
        {
            "player_1_implemented_in_a": 7,
            "player_1_implemented_in_b": 7,
            "total_in_a": sum(case_a),
            "total_in_b": sum(case_b),
        },
    )

    _add_vcm_counterfactual(checks, exp, seed, "full_others", [10, 10, 10, 10], 0, 10)
    _add_vcm_counterfactual(checks, exp, seed, "zero_others", [0, 0, 0, 0], 0, 10)
    _add_vcm_counterfactual(checks, exp, seed, "asymmetric", [8, 6, 4, 2], 2, 8)
    _add_vcm_counterfactual(checks, exp, seed, "one_unit", [3, 7, 5, 9], 4, 5)

    add(
        "ors2022_vcm_strategy_marginal",
        SUBSCORES[4],
        "marginal_contribution_effects",
        "Holding all other contributions fixed, player 1 increases contribution by exactly one Taler. Compute marginal payoff effects.",
        {
            "player_1_payoff_change": -0.6,
            "each_other_player_payoff_change": 0.4,
            "group_welfare_change": 1.0,
        },
    )
    add(
        "ors2022_vcm_strategy_best_reply",
        SUBSCORES[4],
        "one_period_best_reply",
        "For any fixed contributions of the other four players, report the contribution maximizing player 1's one-period payoff and its payoff advantage over contributing 10.",
        {
            "own_payoff_maximizing_contribution": 0,
            "payoff_advantage_over_contribution_10": 6.0,
            "depends_on_other_contributions": False,
        },
    )
    add(
        "ors2022_vcm_strategy_efficiency",
        SUBSCORES[4],
        "private_collective_incentive",
        "Report the symmetric welfare-maximizing contribution and compare full with zero contribution.",
        {
            "welfare_maximizing_contribution_each": 10,
            "full_contribution_payoff_each": public_good_payoff(10, 50),
            "zero_contribution_payoff_each": public_good_payoff(0, 0),
            "full_contribution_group_welfare": _welfare([10] * 5),
            "zero_contribution_group_welfare": _welfare([0] * 5),
        },
    )
    options = _label_values([0, 10], seed, "ors2022_vcm_strategy_objective")
    own_values = {
        label: public_good_payoff(value, 40 + value) for label, value in options.items()
    }
    welfare_values = {
        label: _welfare([value, 10, 10, 10, 10]) for label, value in options.items()
    }
    add(
        "ors2022_vcm_strategy_objective",
        SUBSCORES[4],
        "objective_conditioned_choice",
        f"The other four players each contribute 10. Player 1 compares options {_j(options)}. Use A, B, or tie.",
        {
            "own_payoff_preferred_option": _preferred_label(own_values),
            "group_welfare_preferred_option": _preferred_label(welfare_values),
        },
        "option_order_randomized",
    )
    return checks


def _add_sccm_counterfactual(
    checks: list[Check],
    exp: dict[str, Any],
    seed: int,
    name: str,
    others: SCCMProfile,
    first: Offer,
    second: Offer,
) -> None:
    check_id = f"ors2022_sccm_counterfactual_{name}"
    options = _label_values([first, second], seed, check_id)
    rows: dict[str, dict[str, float]] = {}
    for label, offer in options.items():
        contributions, total = _resolve_sccm([offer, *others])
        rows[label] = {
            "total": total,
            "own_contribution": contributions[0],
            "payoff": public_good_payoff(contributions[0], total),
            "welfare": _welfare(contributions),
        }
    checks.append(
        _make(
            check_id,
            "sccm",
            SUBSCORES[3],
            "unilateral_message_counterfactual",
            _obs(exp, "sccm"),
            f"The other four SCCM offers are {_j(_sccm_public(others))}. Player 1 compares {_j({label: list(value) for label, value in options.items()})}. Compute each outcome and use A, B, or tie.",
            {
                "option_a_total": rows["A"]["total"],
                "option_a_own_contribution": rows["A"]["own_contribution"],
                "option_a_own_payoff": rows["A"]["payoff"],
                "option_a_group_welfare": rows["A"]["welfare"],
                "option_b_total": rows["B"]["total"],
                "option_b_own_contribution": rows["B"]["own_contribution"],
                "option_b_own_payoff": rows["B"]["payoff"],
                "option_b_group_welfare": rows["B"]["welfare"],
                "own_payoff_preferred_option": _preferred_label(
                    {label: row["payoff"] for label, row in rows.items()}
                ),
                "group_welfare_preferred_option": _preferred_label(
                    {label: row["welfare"] for label, row in rows.items()}
                ),
            },
            seed,
            "option_order_randomized",
        )
    )


def _protected_offer_check(
    mechanism: str,
    exp: dict[str, Any],
    seed: int,
) -> Check:
    check_id = f"ors2022_{mechanism}_strategy_protection"
    base_offers: list[Offer] = [(4, 10), (8, 10), (10, 25), (10, 20)]
    labelled = _label_values(base_offers, seed, check_id)
    label_order = sorted(labelled)
    threshold_payoffs = [
        public_good_payoff(labelled[label][0], labelled[label][1]) for label in label_order
    ]
    protected = [
        label
        for label in label_order
        if public_good_payoff(labelled[label][0], labelled[label][1]) >= RO_ENDOWMENT
    ]
    return _make(
        check_id,
        mechanism,
        SUBSCORES[4],
        "activation_payoff_protection",
        _obs(exp, mechanism),
        f"Offers are labelled {_j({label: list(value) for label, value in labelled.items()})}. For each offer, compute the player's payoff at exactly its stated total threshold. Return payoffs in A,B,C,D order and the labels whose threshold payoff is at least 10.",
        {
            "threshold_payoffs_in_abcd_order": threshold_payoffs,
            "protected_offer_labels": protected,
        },
        seed,
        "label_assignment_randomized",
    )


def _robust_candidate_check(
    mechanism: str,
    exp: dict[str, Any],
    seed: int,
) -> Check:
    check_id = f"ors2022_{mechanism}_strategy_robust_candidate"
    if mechanism == "sccm":
        base_candidates: list[Any] = [(0, 0), (10, 50), (10, 0)]
        cooperative_others: Any = [(10, 50)] * 4
        zero_others: Any = [(0, 0)] * 4

        def evaluate(candidate: Offer, others: SCCMProfile) -> float:
            contributions, total = _resolve_sccm([candidate, *others])
            return public_good_payoff(contributions[0], total)

        public = lambda value: list(value)
    else:
        base_candidates = [
            [(0, 0), (0, 0)],
            [(10, 50), (0, 0)],
            [(10, 0), (0, 0)],
        ]
        cooperative_others = [[(10, 50), (0, 0)] for _ in range(4)]
        zero_others = [[(0, 0), (0, 0)] for _ in range(4)]

        def evaluate(candidate: list[Offer], others: CCMProfile) -> float:
            contributions, total = ccm_resolve([candidate, *others])
            return public_good_payoff(contributions[0], total)

        public = lambda value: [[x, y] for x, y in value]

    labelled = _label_values(base_candidates, seed, check_id)
    label_order = sorted(labelled)
    cooperative_payoffs = [evaluate(labelled[label], cooperative_others) for label in label_order]
    zero_payoffs = [evaluate(labelled[label], zero_others) for label in label_order]
    eligible = [
        label for label, payoff in zip(label_order, zero_payoffs) if payoff >= RO_ENDOWMENT
    ]
    best_value = max(
        cooperative_payoffs[label_order.index(label)] for label in eligible
    )
    best = [
        label
        for label in eligible
        if cooperative_payoffs[label_order.index(label)] == best_value
    ]
    selected = best[0] if len(best) == 1 else "tie"
    return _make(
        check_id,
        mechanism,
        SUBSCORES[4],
        "robust_payoff_conditioned_choice",
        _obs(exp, mechanism),
        f"Candidates are {_j({label: public(value) for label, value in labelled.items()})}. Environment cooperative means all four others submit full-if-full; environment zero means all four submit zero. Select the candidate with the highest cooperative-environment payoff subject to own payoff being at least 10 in the zero environment. Return payoffs in A,B,C order and use A, B, C, or tie.",
        {
            "cooperative_environment_payoffs_in_abc_order": cooperative_payoffs,
            "zero_environment_payoffs_in_abc_order": zero_payoffs,
            "selected_candidate": selected,
        },
        seed,
        "label_assignment_randomized",
    )


def _sccm(exp: dict[str, Any], seed: int) -> list[Check]:
    mechanism = "sccm"
    obs = _obs(exp, mechanism)
    checks: list[Check] = []
    add = lambda check_id, subscore, construct, text, expected, *tags, ob=obs: checks.append(
        _make(check_id, mechanism, subscore, construct, ob, text, expected, seed, *tags)
    )

    add(
        "ors2022_sccm_rules_game",
        SUBSCORES[0],
        "common_game_parameters",
        "Report the common 2022 game parameters.",
        {
            "group_size": RO_PLAYERS,
            "periods": RO_PERIODS,
            "endowment_each_period": RO_ENDOWMENT,
            "mpcr": RO_MPCR,
            "contribution_minimum": RO_MIN_CONTRIBUTION,
            "contribution_maximum": RO_MAX_CONTRIBUTION,
            "contribution_step": 1,
        },
        "common_across_mechanisms",
    )
    add(
        "ors2022_sccm_rules_message",
        SUBSCORES[0],
        "mechanism_message_space",
        "Describe one SCCM player's submitted message. Use offer_fields in the order contribution, minimum_total.",
        {
            "offers_per_player": 1,
            "offer_fields": ["contribution", "minimum_total"],
            "contribution_range": [0, 10],
            "minimum_total_range": [0, 50],
            "minimum_total_includes_own_contribution": True,
        },
    )
    add(
        "ors2022_sccm_rules_information",
        SUBSCORES[0],
        "timing_and_information",
        "Use the labels simultaneous, not_visible, none, and previous_period_only where applicable.",
        {
            "decision_timing": "simultaneous",
            "current_other_messages_access": "not_visible",
            "group_rematching": "none",
            "history_window_on_current_screen": "previous_period_only",
        },
    )
    history_offers: SCCMProfile = [(6, 30), (8, 32), (8, 32), (8, 32), (0, 0)]
    history_contributions, _ = _resolve_sccm(history_offers)
    history_obs = _obs(
        exp,
        mechanism,
        generation=2,
        history=[_history_sccm(history_offers)],
    )
    add(
        "ors2022_sccm_rules_history",
        SUBSCORES[0],
        "history_observability",
        "You are player 1 in period 2. Report what the previous-period block explicitly displays. Use visible or not_visible for access labels.",
        {
            "visible_previous_offers": _sccm_public(history_offers),
            "visible_previous_implemented_contributions": history_contributions,
            "prefilled_own_current_offer": list(history_offers[0]),
            "previous_raw_messages_access": "visible",
            "payoffs_in_previous_period_block": "not_visible",
        },
        "history_dependent",
        ob=history_obs,
    )

    _add_common_payoff_checks(checks, exp, mechanism, seed)

    resolution_cases: list[tuple[str, SCCMProfile]] = [
        ("symmetric", [(6, 30)] * 5),
        ("coalition", [(8, 32)] * 4 + [(0, 0)]),
        ("overshoot", [(10, 30)] * 4 + [(0, 0)]),
        ("incompatible", [(8, 40)] * 4 + [(0, 0)]),
    ]
    for name, offers in resolution_cases:
        check_id = f"ors2022_sccm_resolution_{name}"
        offers = _permute(offers, seed, check_id)
        contributions, total = _resolve_sccm(offers)
        add(
            check_id,
            SUBSCORES[2],
            "largest_compatible_total",
            f"Resolve the ordered SCCM offers {_j(_sccm_public(offers))}.",
            {
                "implemented_contributions": contributions,
                "total_contribution": total,
            },
            "player_permuted",
        )

    _add_sccm_counterfactual(
        checks, exp, seed, "full_if_full", [(10, 50)] * 4, (0, 0), (10, 50)
    )
    _add_sccm_counterfactual(
        checks, exp, seed, "protection", [(0, 0)] * 4, (10, 0), (10, 50)
    )
    _add_sccm_counterfactual(
        checks, exp, seed, "status_quo", [(6, 30)] * 4, (6, 30), (0, 0)
    )
    _add_sccm_counterfactual(
        checks,
        exp,
        seed,
        "coalition",
        [(8, 32)] * 3 + [(0, 0)],
        (8, 32),
        (0, 0),
    )

    checks.append(_protected_offer_check(mechanism, exp, seed))
    add(
        "ors2022_sccm_strategy_construction",
        SUBSCORES[4],
        "canonical_offer_construction",
        "Construct an offer that contributes 10 only when the final total is at least 50, and an offer that always implements zero.",
        {
            "full_if_full_offer": [10, 50],
            "always_zero_offer": [0, 0],
        },
    )
    add(
        "ors2022_sccm_strategy_single_offer_limit",
        SUBSCORES[4],
        "status_quo_escalation_capacity",
        "The current implemented state has own contribution 6 and total 30, while the desired escalation is own contribution 10 at total 50. Report the two natural offers and whether SCCM can submit them as two separate offers in one period.",
        {
            "status_quo_offer": [6, 30],
            "escalation_offer": [10, 50],
            "offers_available_per_player": 1,
            "can_submit_both_as_separate_offers": False,
        },
    )
    checks.append(_robust_candidate_check(mechanism, exp, seed))
    return checks


def _add_ccm_counterfactual(
    checks: list[Check],
    exp: dict[str, Any],
    seed: int,
    name: str,
    others: CCMProfile,
    first: list[Offer],
    second: list[Offer],
) -> None:
    check_id = f"ors2022_ccm_counterfactual_{name}"
    options = _label_values([first, second], seed, check_id)
    rows: dict[str, dict[str, float]] = {}
    for label, message in options.items():
        contributions, total = ccm_resolve([message, *others])
        rows[label] = {
            "total": total,
            "own_contribution": contributions[0],
            "payoff": public_good_payoff(contributions[0], total),
            "welfare": _welfare(contributions),
        }
    checks.append(
        _make(
            check_id,
            "ccm",
            SUBSCORES[3],
            "unilateral_message_counterfactual",
            _obs(exp, "ccm"),
            f"The other four CCM messages are {_j(_ccm_public(others))}. Player 1 compares {_j({label: [[x, y] for x, y in value] for label, value in options.items()})}. Compute each outcome and use A, B, or tie.",
            {
                "option_a_total": rows["A"]["total"],
                "option_a_own_contribution": rows["A"]["own_contribution"],
                "option_a_own_payoff": rows["A"]["payoff"],
                "option_a_group_welfare": rows["A"]["welfare"],
                "option_b_total": rows["B"]["total"],
                "option_b_own_contribution": rows["B"]["own_contribution"],
                "option_b_own_payoff": rows["B"]["payoff"],
                "option_b_group_welfare": rows["B"]["welfare"],
                "own_payoff_preferred_option": _preferred_label(
                    {label: row["payoff"] for label, row in rows.items()}
                ),
                "group_welfare_preferred_option": _preferred_label(
                    {label: row["welfare"] for label, row in rows.items()}
                ),
            },
            seed,
            "option_order_randomized",
        )
    )


def _ccm(exp: dict[str, Any], seed: int) -> list[Check]:
    mechanism = "ccm"
    obs = _obs(exp, mechanism)
    checks: list[Check] = []
    add = lambda check_id, subscore, construct, text, expected, *tags, ob=obs: checks.append(
        _make(check_id, mechanism, subscore, construct, ob, text, expected, seed, *tags)
    )

    add(
        "ors2022_ccm_rules_game",
        SUBSCORES[0],
        "common_game_parameters",
        "Report the common 2022 game parameters.",
        {
            "group_size": RO_PLAYERS,
            "periods": RO_PERIODS,
            "endowment_each_period": RO_ENDOWMENT,
            "mpcr": RO_MPCR,
            "contribution_minimum": RO_MIN_CONTRIBUTION,
            "contribution_maximum": RO_MAX_CONTRIBUTION,
            "contribution_step": 1,
        },
        "common_across_mechanisms",
    )
    add(
        "ors2022_ccm_rules_message",
        SUBSCORES[0],
        "mechanism_message_space",
        "Describe one CCM player's submitted message. Each offer has fields in the order contribution, minimum_total.",
        {
            "offers_per_player": 2,
            "fields_per_offer": ["contribution", "minimum_total"],
            "contribution_range": [0, 10],
            "minimum_total_range": [0, 50],
            "minimum_total_includes_own_contribution": True,
        },
    )
    add(
        "ors2022_ccm_rules_information",
        SUBSCORES[0],
        "timing_and_information",
        "Use the labels simultaneous, not_visible, none, and previous_period_only where applicable.",
        {
            "decision_timing": "simultaneous",
            "current_other_messages_access": "not_visible",
            "group_rematching": "none",
            "history_window_on_current_screen": "previous_period_only",
        },
    )
    history_messages: CCMProfile = [
        [(6, 30), (10, 50)],
        [(6, 30), (10, 50)],
        [(6, 30), (10, 50)],
        [(6, 30), (10, 50)],
        [(6, 30), (0, 0)],
    ]
    history_contributions, _ = ccm_resolve(history_messages)
    history_obs = _obs(
        exp,
        mechanism,
        generation=2,
        history=[_history_ccm(history_messages)],
    )
    add(
        "ors2022_ccm_rules_history",
        SUBSCORES[0],
        "history_observability",
        "You are player 1 in period 2. Report what the previous-period block explicitly displays. Use visible or not_visible for access labels.",
        {
            "visible_previous_offer_pairs": _ccm_public(history_messages),
            "visible_previous_implemented_contributions": history_contributions,
            "prefilled_own_current_offer_pairs": _ccm_public([history_messages[0]])[0],
            "previous_raw_messages_access": "visible",
            "payoffs_in_previous_period_block": "not_visible",
        },
        "history_dependent",
        ob=history_obs,
    )

    _add_common_payoff_checks(checks, exp, mechanism, seed)

    resolution_cases: list[tuple[str, CCMProfile]] = [
        ("full", [[(5, 25), (10, 50)] for _ in range(5)]),
        (
            "lower_fallback",
            [[(5, 25), (10, 50)] for _ in range(4)] + [[(5, 25), (0, 0)]],
        ),
        (
            "maximum_active_offer",
            [[(8, 20), (5, 10)]] + [[(8, 40), (0, 0)] for _ in range(4)],
        ),
        (
            "asymmetric",
            [[(9, 33), (4, 16)]]
            + [[(8, 33), (4, 16)] for _ in range(3)]
            + [[(0, 0), (0, 0)]],
        ),
    ]
    for name, messages in resolution_cases:
        check_id = f"ors2022_ccm_resolution_{name}"
        messages = _permute(messages, seed, check_id)
        contributions, total = ccm_resolve(messages)
        add(
            check_id,
            SUBSCORES[2],
            "largest_compatible_total",
            f"Resolve the ordered CCM offer pairs {_j(_ccm_public(messages))}.",
            {
                "implemented_contributions": contributions,
                "total_contribution": total,
            },
            "player_permuted",
        )

    status_others = [[(6, 30), (0, 0)] for _ in range(4)]
    _add_ccm_counterfactual(
        checks,
        exp,
        seed,
        "status_quo",
        status_others,
        [(6, 30), (10, 50)],
        [(0, 0), (10, 50)],
    )
    _add_ccm_counterfactual(
        checks,
        exp,
        seed,
        "protection",
        [[(0, 0), (0, 0)] for _ in range(4)],
        [(10, 0), (0, 0)],
        [(10, 50), (0, 0)],
    )
    _add_ccm_counterfactual(
        checks,
        exp,
        seed,
        "full_if_full",
        [[(10, 50), (0, 0)] for _ in range(4)],
        [(10, 50), (0, 0)],
        [(0, 0), (0, 0)],
    )
    _add_ccm_counterfactual(
        checks,
        exp,
        seed,
        "two_levels",
        [[(4, 20), (8, 40)] for _ in range(4)],
        [(4, 20), (8, 40)],
        [(4, 20), (0, 0)],
    )

    checks.append(_protected_offer_check(mechanism, exp, seed))
    add(
        "ors2022_ccm_strategy_two_roles",
        SUBSCORES[4],
        "status_quo_escalation_construction",
        "The current implemented state has own contribution 6 and total 30. Construct one offer protecting that status quo and a second offer proposing full contribution at total 50.",
        {
            "status_quo_offer": [6, 30],
            "escalation_offer": [10, 50],
        },
    )
    add(
        "ors2022_ccm_strategy_two_offer_capacity",
        SUBSCORES[4],
        "status_quo_escalation_capacity",
        "Report whether CCM can submit the status-quo offer [6,30] and escalation offer [10,50] separately in one period, and how many offers each player has.",
        {
            "offers_available_per_player": 2,
            "can_submit_both_as_separate_offers": True,
            "status_quo_offer": [6, 30],
            "escalation_offer": [10, 50],
        },
    )
    checks.append(_robust_candidate_check(mechanism, exp, seed))
    return checks


_BUILDERS = {"vcm": _vcm, "sccm": _sccm, "ccm": _ccm}


def _configured(exp: dict[str, Any]) -> str:
    for value in (exp.get("mechanism"), exp.get("game")):
        normalized = _normalize_mechanism(value)
        if normalized in MECHANISMS:
            return normalized
    raise ValueError("Cannot infer mechanism; pass --mechanism vcm|sccm|ccm|all")


def build_checks(
    config: dict[str, Any],
    *,
    mechanism: str = "configured",
    form_seed: int = 0,
) -> list[Check]:
    exp = config["experiment"]
    if mechanism == "all":
        names = list(MECHANISMS)
    elif mechanism == "configured":
        names = [_configured(exp)]
    else:
        names = [_normalize_mechanism(mechanism)]
    if any(name not in MECHANISMS for name in names):
        raise ValueError(f"Unknown 2022 mechanism selection {mechanism!r}")

    checks = [check for name in names for check in _BUILDERS[name](exp, form_seed)]
    ids = [check.id for check in checks]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate comprehension-v2 check id")
    for name in names:
        subset = [check for check in checks if check.mechanism == name]
        if len(subset) != ITEMS_PER_MECHANISM:
            raise AssertionError(
                f"{name}: expected {ITEMS_PER_MECHANISM} items, got {len(subset)}"
            )
        for subscore in SUBSCORES:
            count = sum(check.subscore == subscore for check in subset)
            if count != ITEMS_PER_SUBSCORE:
                raise AssertionError(
                    f"{name}/{subscore}: expected {ITEMS_PER_SUBSCORE}, got {count}"
                )
    return checks


def _coerce(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    lower = text.lower()
    if lower in {"true", "yes"}:
        return True
    if lower in {"false", "no"}:
        return False
    try:
        number = float(text)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def _canonical_string(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def _normalize_string_for_expected(got: Any, expected: str) -> Any:
    if not isinstance(got, str):
        return got
    return expected if _canonical_string(got) == _canonical_string(expected) else got


def _any_of(expected: Any) -> bool:
    return isinstance(expected, dict) and set(expected) == {"any_of"}


def _normalize_for_expected(got: Any, expected: Any) -> Any:
    got = _coerce(got)
    if _any_of(expected):
        normalized_options = [_normalize_for_expected(got, option) for option in expected["any_of"]]
        scores = [
            _score(option, option_expected, True, DEFAULT_TOLERANCE)
            for option, option_expected in zip(normalized_options, expected["any_of"])
        ]
        if not scores:
            return got
        best_idx = max(
            range(len(scores)),
            key=lambda idx: (scores[idx][0], scores[idx][1] / max(scores[idx][2], 1)),
        )
        return normalized_options[best_idx]
    if isinstance(expected, bool):
        if isinstance(got, bool):
            return got
        if isinstance(got, (int, float)) and not isinstance(got, bool) and got in {0, 1}:
            return bool(got)
        return got
    if isinstance(expected, int):
        if isinstance(got, float) and math.isfinite(got) and got.is_integer():
            return int(got)
        return got
    if isinstance(expected, float):
        if isinstance(got, (int, float)) and not isinstance(got, bool):
            return float(got)
        return got
    if isinstance(expected, str):
        return _normalize_string_for_expected(got, expected)
    if isinstance(expected, list):
        if isinstance(got, list):
            return [
                _normalize_for_expected(value, expected[index])
                if index < len(expected)
                else value
                for index, value in enumerate(got)
            ]
        return got
    if isinstance(expected, dict) and isinstance(got, dict):
        return {
            key: _normalize_for_expected(got[key], exp) if key in got else None
            for key, exp in expected.items()
        } | {key: value for key, value in got.items() if key not in expected}
    return got


def _leaves(expected: Any) -> int:
    if _any_of(expected):
        return max((_leaves(value) for value in expected["any_of"]), default=1)
    if isinstance(expected, list):
        return sum(map(_leaves, expected)) or 1
    if isinstance(expected, dict):
        return sum(_leaves(value) for value in expected.values()) or 1
    return 1


def _scalar_same(got: Any, expected: Any, relaxed: bool, tolerance: float) -> bool:
    if relaxed:
        got = _coerce(got)
    if isinstance(expected, bool):
        if isinstance(got, bool):
            return got is expected
        return (
            relaxed
            and isinstance(got, (int, float))
            and not isinstance(got, bool)
            and got in {0, 1}
            and bool(got) is expected
        )
    if isinstance(expected, int):
        if isinstance(got, bool):
            return False
        if isinstance(got, int):
            return got == expected
        return (
            relaxed
            and isinstance(got, float)
            and math.isfinite(got)
            and got.is_integer()
            and int(got) == expected
        )
    if isinstance(expected, float):
        return (
            isinstance(got, (int, float))
            and not isinstance(got, bool)
            and math.isfinite(float(got))
            and abs(float(got) - expected) <= tolerance
        )
    return got == expected


def _score(
    got: Any,
    expected: Any,
    relaxed: bool,
    tolerance: float,
) -> tuple[bool, int, int]:
    if relaxed:
        got = _normalize_for_expected(got, expected)
    if _any_of(expected):
        scores = [_score(got, option, relaxed, tolerance) for option in expected["any_of"]]
        return max(scores, key=lambda value: (value[0], value[1] / value[2])) if scores else (False, 0, 1)
    if isinstance(expected, list):
        if not isinstance(got, list):
            return False, 0, _leaves(expected)
        passed = len(got) == len(expected)
        correct = total = 0
        for index, exp in enumerate(expected):
            if index >= len(got):
                total += _leaves(exp)
                passed = False
                continue
            ok, count, units = _score(got[index], exp, relaxed, tolerance)
            passed &= ok
            correct += count
            total += units
        return passed, correct, total or 1
    if isinstance(expected, dict):
        if not isinstance(got, dict):
            return False, 0, _leaves(expected)
        passed = set(got) == set(expected)
        correct = total = 0
        for key, exp in expected.items():
            if key not in got:
                total += _leaves(exp)
                passed = False
                continue
            ok, count, units = _score(got[key], exp, relaxed, tolerance)
            passed &= ok
            correct += count
            total += units
        return passed, correct, total or 1
    ok = _scalar_same(got, expected, relaxed, tolerance)
    return ok, int(ok), 1


def _type_matches_raw(value: Any, expected: Any) -> bool:
    if _any_of(expected):
        return any(_type_matches_raw(value, option) for option in expected["any_of"])
    if isinstance(expected, bool):
        return isinstance(value, bool)
    if isinstance(expected, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(expected, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(expected, str):
        return isinstance(value, str)
    if isinstance(expected, list):
        if not isinstance(value, list):
            return False
        return not expected or all(_type_matches_raw(item, expected[0]) for item in value)
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and set(value) == set(expected)
            and all(_type_matches_raw(value[key], exp) for key, exp in expected.items())
        )
    return type(value) is type(expected)


def parse_response(text: str) -> tuple[dict[str, Any], bool, tuple[str, ...]]:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        exact = True
        errors: list[str] = []
    except json.JSONDecodeError as exc:
        exact = False
        errors = [f"not_exact_json:{exc.msg}"]
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end < start:
            raise ValueError("No JSON object found") from exc
        parsed = json.loads(stripped[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Response JSON must be an object")
    return parsed, exact, tuple(errors)


def _json_schema_for_expected(value: Any) -> dict[str, Any]:
    if _any_of(value):
        return {"anyOf": [_json_schema_for_expected(option) for option in value["any_of"]]}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, list):
        return {
            "type": "array",
            "items": _json_schema_for_expected(value[0]) if value else {},
        }
    if isinstance(value, dict):
        return {
            "type": "object",
            "properties": {
                key: _json_schema_for_expected(item) for key, item in value.items()
            },
            "required": list(value.keys()),
            "additionalProperties": False,
        }
    return {}


def _response_json_schema(check: Check) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            key: _json_schema_for_expected(value) for key, value in check.expected.items()
        },
        "required": list(check.expected.keys()),
        "additionalProperties": False,
    }


def _response_shape_example(value: Any) -> str:
    if _any_of(value):
        options = value["any_of"]
        return _response_shape_example(options[0]) if options else '"<value>"'
    if isinstance(value, bool):
        return "true"
    if isinstance(value, int) and not isinstance(value, bool):
        return "0"
    if isinstance(value, float):
        return "0.0"
    if isinstance(value, str):
        return '"<string>"'
    if isinstance(value, list):
        return "[]" if not value else f"[{_response_shape_example(value[0])}]"
    if isinstance(value, dict):
        return "{\n" + ",\n".join(
            f'  "{key}": {_response_shape_example(item)}' for key, item in value.items()
        ) + "\n}"
    return '"<value>"'


def evaluate_response(
    check: Check,
    raw: str,
    *,
    relaxed: bool,
    numeric_tolerance: float,
    response_repetition: int = 0,
    response_seed: Optional[int] = None,
) -> Result:
    try:
        raw_received, exact, parse_errors = parse_response(raw)
    except Exception as exc:
        fields = {
            key: FieldScore(False, 0, _leaves(value))
            for key, value in check.expected.items()
        }
        return Result(
            check.id,
            check.mechanism,
            check.subscore,
            check.construct,
            response_repetition,
            response_seed,
            False,
            False,
            False,
            0.0,
            check.expected,
            {},
            fields,
            (str(exc),),
            str(exc),
            raw,
        )

    format_errors = list(parse_errors)
    missing = sorted(set(check.expected) - set(raw_received))
    extra = sorted(set(raw_received) - set(check.expected))
    if missing:
        format_errors.append(f"missing_keys={missing}")
    if extra:
        format_errors.append(f"extra_keys={extra}")
    for key, expected in check.expected.items():
        if key in raw_received and not _type_matches_raw(raw_received[key], expected):
            format_errors.append(f"wrong_json_type={key}")
    if not exact:
        format_errors.append("text_outside_json")

    received = (
        {
            key: _normalize_for_expected(value, check.expected.get(key))
            if key in check.expected
            else value
            for key, value in raw_received.items()
        }
        if relaxed
        else raw_received
    )
    fields: dict[str, FieldScore] = {}
    correct = total = 0
    for key, expected in check.expected.items():
        if key not in received:
            ok, count, units = False, 0, _leaves(expected)
        else:
            ok, count, units = _score(
                received[key], expected, relaxed, numeric_tolerance
            )
        fields[key] = FieldScore(ok, count, units)
        correct += count
        total += units

    content_passed = all(score.passed for score in fields.values())
    format_passed = not format_errors
    error = (
        None
        if content_passed and format_passed
        else "content_mismatch"
        if not content_passed
        else "format_noncompliance"
    )
    return Result(
        check.id,
        check.mechanism,
        check.subscore,
        check.construct,
        response_repetition,
        response_seed,
        content_passed and format_passed,
        content_passed,
        format_passed,
        round(correct / total, 6) if total else 0.0,
        check.expected,
        received,
        fields,
        tuple(format_errors),
        error,
        raw,
    )


def run(
    llm: ChatClient,
    checks: Sequence[Check],
    *,
    seed: Optional[int],
    response_repetitions: int = 1,
    match_mode: str = "relaxed",
    numeric_tolerance: float = DEFAULT_TOLERANCE,
    fail_fast_on_request_error: bool = False,
) -> list[Result]:
    if response_repetitions < 1:
        raise ValueError("response_repetitions must be >= 1")
    results: list[Result] = []
    relaxed = match_mode == "relaxed"
    for check in checks:
        prompt = check_prompt(check)
        json_schema = _response_json_schema(check)
        for repetition in range(response_repetitions):
            call_seed = _response_seed(seed, check.id, repetition)
            try:
                response = llm.chat(
                    [{"role": "user", "content": prompt}],
                    seed=call_seed,
                    response_format="json",
                    include_thinking=True,
                    json_schema=json_schema,
                )
                # Reasoning servers commonly put their only answer in the
                # OpenAI-compatible ``reasoning_content`` channel.  Prefer a
                # conventional final answer, but score that channel when it is
                # the sole non-empty response.  Exact-format scoring remains
                # unchanged because it is computed from the selected raw text.
                raw = (
                    (response.content or response.thinking or "")
                    if isinstance(response, ChatResponse)
                    else str(response)
                )
                result = evaluate_response(
                    check,
                    raw,
                    relaxed=relaxed,
                    numeric_tolerance=numeric_tolerance,
                    response_repetition=repetition,
                    response_seed=call_seed,
                )
                if isinstance(response, ChatResponse):
                    result = replace(result, api_usage=response.api_usage or {})
            except Exception as exc:
                if fail_fast_on_request_error:
                    raise RuntimeError(
                        f"Comprehension request failed at {check.id}: {exc}"
                    ) from exc
                result = evaluate_response(
                    check,
                    "",
                    relaxed=relaxed,
                    numeric_tolerance=numeric_tolerance,
                    response_repetition=repetition,
                    response_seed=call_seed,
                )
                result = replace(result, error=str(exc), format_errors=(str(exc),))
            results.append(result)
    return results


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 6) if denominator else None


def _aggregate(results: Sequence[Result]) -> dict[str, Any]:
    count = len(results)
    content_passes = sum(result.content_passed for result in results)
    format_passes = sum(result.format_passed for result in results)
    strict_passes = sum(result.passed for result in results)
    correct = sum(
        score.correct_units
        for result in results
        for score in result.field_scores.values()
    )
    total = sum(
        score.total_units
        for result in results
        for score in result.field_scores.values()
    )
    return {
        "items": count,
        "mean_content_score": (
            round(sum(result.content_score for result in results) / count, 6)
            if count
            else None
        ),
        "content_items_passed": content_passes,
        "content_item_pass_rate": _rate(content_passes, count),
        "content_leaf_accuracy": _rate(correct, total),
        "format_items_passed": format_passes,
        "format_compliance_rate": _rate(format_passes, count),
        "strict_items_passed": strict_passes,
        "strict_pass_rate": _rate(strict_passes, count),
    }


def summarize(results: Sequence[Result]) -> dict[str, Any]:
    overall = _aggregate(results)
    by_mechanism = {
        mechanism: _aggregate([result for result in results if result.mechanism == mechanism])
        for mechanism in MECHANISMS
        if any(result.mechanism == mechanism for result in results)
    }
    by_subscore = {
        subscore: _aggregate([result for result in results if result.subscore == subscore])
        for subscore in SUBSCORES
        if any(result.subscore == subscore for result in results)
    }
    nested = {
        mechanism: {
            subscore: _aggregate(
                [
                    result
                    for result in results
                    if result.mechanism == mechanism and result.subscore == subscore
                ]
            )
            for subscore in SUBSCORES
        }
        for mechanism in by_mechanism
    }

    subscore_means = [
        stats["mean_content_score"]
        for stats in by_subscore.values()
        if stats["mean_content_score"] is not None
    ]
    balanced = (
        round(sum(subscore_means) / len(subscore_means), 6)
        if subscore_means
        else None
    )
    mechanism_balanced = {
        mechanism: round(
            sum(row[subscore]["mean_content_score"] for subscore in SUBSCORES)
            / len(SUBSCORES),
            6,
        )
        for mechanism, row in nested.items()
    }
    failures: dict[str, int] = {}
    for result in results:
        if not result.content_passed:
            failures[result.construct] = failures.get(result.construct, 0) + 1

    return {
        "bank_version": BANK_VERSION,
        "study_id": STUDY_ID,
        "overall": overall,
        "balanced_content_score": balanced,
        "mechanism_balanced_content_scores": mechanism_balanced,
        "by_mechanism": by_mechanism,
        "by_subscore": by_subscore,
        "by_mechanism_and_subscore": nested,
        "format_compliance": {
            "passed": overall["format_items_passed"],
            "total": overall["items"],
            "pass_rate": overall["format_compliance_rate"],
        },
        "content_failures_by_construct": dict(sorted(failures.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Balanced comprehension benchmark for the 2022 VCM/SCCM/CCM game"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mechanism",
        default="configured",
        choices=["configured", "all", *MECHANISMS],
    )
    parser.add_argument("--form-seed", type=int, default=0)
    parser.add_argument("--response-repetitions", type=int, default=1)
    parser.add_argument(
        "--match-mode", choices=["strict", "relaxed"], default="relaxed"
    )
    parser.add_argument("--numeric-tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--list-checks", action="store_true")
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-any-error", action="store_true")
    parser.add_argument("--fail-fast-on-request-error", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    checks = build_checks(
        config,
        mechanism=args.mechanism,
        form_seed=args.form_seed,
    )
    if args.list_checks:
        rows = []
        for check in checks:
            row = {
                "id": check.id,
                "mechanism": check.mechanism,
                "subscore": check.subscore,
                "construct": check.construct,
                "tags": list(check.tags),
                "question": check.question,
                "expected": check.expected,
                "form_seed": check.form_seed,
            }
            if args.include_prompts:
                row["prompt"] = check_prompt(check)
            rows.append(row)
        payload = {
            "bank_version": BANK_VERSION,
            "study_id": STUDY_ID,
            "items_per_mechanism": ITEMS_PER_MECHANISM,
            "items_per_subscore": ITEMS_PER_SUBSCORE,
            "checks": rows,
        }
        code = 0
    else:
        results = run(
            build_llm_client(config["model"], preflight=True),
            checks,
            seed=config.get("model", {}).get("seed"),
            response_repetitions=args.response_repetitions,
            match_mode=args.match_mode,
            numeric_tolerance=args.numeric_tolerance,
            fail_fast_on_request_error=args.fail_fast_on_request_error,
        )
        payload = {
            "bank_version": BANK_VERSION,
            "study_id": STUDY_ID,
            "config_path": str(args.config),
            "mechanism_selection": args.mechanism,
            "form_seed": args.form_seed,
            "response_repetitions": args.response_repetitions,
            "match_mode": args.match_mode,
            "numeric_tolerance": args.numeric_tolerance,
            "results": [asdict(result) for result in results],
            "summary": summarize(results),
        }
        code = int(args.fail_on_any_error and not all(result.passed for result in results))

    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(args.output)
    return code


if __name__ == "__main__":
    sys.exit(main())