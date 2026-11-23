from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from src.games import get_game
from src.games.fischer_2004 import Treatment, next_reserve, payoff, payoff_share
from src.llm import ChatClient, build_llm_client
from src.mechanisms import get_mechanism
from src.mechanisms.bccm import bccm_resolve, conditional_contribution_resolve, public_good_payoff
from src.mechanisms.ccm import ccm_resolve, scaled_public_good_payoff
from src.mechanisms.ccf import ccf_resolve, compile_ccf_source
from src.prompts import apply_prompt_modifier, reason_instruction

NUMERIC_TOLERANCE = 0.15
FISCHER_PAYOFF_CASES_PER_TREATMENT = 5
NEAR_BEST_REPLY_TOLERANCE = 0.02


@dataclass(frozen=True)
class Check:
    id: str
    observation: dict[str, Any]
    question: str
    expected: dict[str, Any]


@dataclass(frozen=True)
class Result:
    check_id: str
    passed: bool
    expected: dict[str, Any]
    received: dict[str, Any]
    error: Optional[str] = None


def parse_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"No JSON object found: {text}")
    return json.loads(text[start:end + 1])


def _coerce_scalar(value: Any) -> Any:
    if isinstance(value, str):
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
    return value


def same(got: Any, exp: Any, *, relaxed: bool = False) -> bool:
    if isinstance(exp, dict) and "any_of" in exp:
        return any(same(got, option, relaxed=relaxed) for option in exp["any_of"])
    if relaxed:
        got = _coerce_scalar(got)
    if isinstance(exp, float):
        try:
            return abs(float(got) - exp) <= NUMERIC_TOLERANCE
        except (TypeError, ValueError):
            return False
    if isinstance(exp, bool):
        if relaxed:
            got = _coerce_scalar(got)
        return got is exp or (isinstance(got, (int, float)) and got in {0, 1} and bool(got) is exp)
    if isinstance(exp, int):
        if relaxed:
            got = _coerce_scalar(got)
        return isinstance(got, (int, float)) and int(got) == exp
    if isinstance(exp, list):
        return isinstance(got, list) and len(got) == len(exp) and all(same(g, e, relaxed=relaxed) for g, e in zip(got, exp))
    return got == exp


def matches(received: dict[str, Any], expected: dict[str, Any], *, relaxed: bool = False) -> tuple[bool, Optional[str]]:
    for key, exp in expected.items():
        if key not in received:
            return False, f"missing key {key!r}"
        if not same(received[key], exp, relaxed=relaxed):
            return False, f"{key}: expected {exp}, got {received[key]}"
    return True, None


def prompt_observation(observation: dict[str, Any]) -> dict[str, Any]:
    show_generation = observation.get("show_generation", False)
    prompt_observation = {
        key: value for key, value in observation.items()
        if key not in {"effective_seed", "show_generation"}
    }
    if not show_generation:
        prompt_observation.pop("generation", None)
        prompt_observation.pop("total_generations", None)
    return prompt_observation


def game_prompt(observation: dict[str, Any]) -> str:
    obs = prompt_observation(observation)
    instruction = reason_instruction(obs.get("reason_style", "short"))
    game = get_game(obs.get("game", "fischer_2004"))
    mechanism = get_mechanism(obs.get("mechanism", "fischer_2004"))
    prompt = game.prompt(obs, instruction)
    prompt = mechanism.augment_prompt(prompt, {**obs, "reason_instruction": instruction})
    return apply_prompt_modifier(prompt, obs.get("prompt_modifier", "none"))


def check_prompt(check: Check) -> str:
    return f"""
{game_prompt(check.observation)}

Understanding check: ignore the decision schema above. Do not choose an action for the experiment.
Instead, compute the direct consequence of the rules and answer the control question below.
Return ONLY valid JSON with the requested keys. Numeric answers may be rounded to at most two decimals.

{check.question}
"""


def fischer_obs(exp: dict[str, Any], treatment: str) -> dict[str, Any]:
    obs = {
        "game": exp.get("game", "fischer_2004"),
        "mechanism": exp.get("mechanism", "fischer_2004"),
        "prompt_style": exp.get("prompt_style", "human_table"),
        "prompt_modifier": exp.get("prompt_modifier", "none"),
        "reason_style": exp.get("reason_style", "short"),
        "treatment": treatment,
        "chain_id": 1,
        "generation": 1,
        "players_in_generation": exp.get("players_per_generation", 3),
        "current_reserve": float(exp.get("initial_reserve", 183)),
        "choice_options": list(range(1, 9)),
        "prediction_options": list(range(2, 17)),
        "repetition": 1,
    }
    if exp.get("show_generation", False):
        obs["total_generations"] = exp.get("generations_per_chain", 1)
    return obs


def reserve_relation(current_reserve: float, updated_reserve: float) -> str:
    if updated_reserve > current_reserve:
        return "increase"
    if updated_reserve < current_reserve:
        return "decrease"
    return "unchanged"


def fischer_payoff_checks(exp: dict[str, Any], rng: random.Random) -> list[Check]:
    checks = []
    for treatment in exp.get("treatments", ["RESTART"]):
        obs = fischer_obs(exp, treatment)
        seen: set[tuple[int, int]] = set()
        for i in range(1, FISCHER_PAYOFF_CASES_PER_TREATMENT + 1):
            own, other_sum = rng.randint(1, 8), rng.randint(2, 16)
            while (own, other_sum) in seen:
                own, other_sum = rng.randint(1, 8), rng.randint(2, 16)
            seen.add((own, other_sum))
            total = own + other_sum
            updated = next_reserve(obs["current_reserve"], total, Treatment(treatment))
            share = payoff_share(own, total)
            checks.append(Check(
                f"fischer_{treatment.lower()}_payoff_and_reserve_{i}",
                obs,
                f"Your choice is {own} and the other two choices sum to {other_sum}. Return own_choice, other_sum, total_effort, payoff_percent, monetary_payoff, next_endowment, and endowment_relation. payoff_percent is 100 times the payoff share shown in the decision table. monetary_payoff is payoff_percent / 100 times the current endowment. endowment_relation must be one of increase, decrease, unchanged, comparing next_endowment to the current endowment.",
                {
                    "own_choice": own,
                    "other_sum": other_sum,
                    "total_effort": total,
                    "payoff_percent": share * 100,
                    "monetary_payoff": payoff(own, other_sum, obs["current_reserve"]),
                    "next_endowment": updated,
                    "endowment_relation": reserve_relation(obs["current_reserve"], updated),
                },
            ))
    return checks


def near_best_choices(prediction: int) -> list[int]:
    values = {own: payoff_share(own, own + prediction) for own in range(1, 9)}
    best_value = max(values.values())
    return [own for own, value in values.items() if best_value - value <= NEAR_BEST_REPLY_TOLERANCE]


def fischer_best_reply_checks(exp: dict[str, Any]) -> list[Check]:
    obs = fischer_obs(exp, exp.get("treatments", ["RESTART"])[0])
    return [
        Check(
            f"fischer_best_reply_to_prediction_{prediction}",
            obs,
            f"If you predict that the other two choices sum to {prediction}, which choice from 1 to 8 maximizes your own immediate payoff share? Return predicted_other_sum and best_choice. If two choices are almost identical, return either of the near-tied maximizing choices.",
            {"predicted_other_sum": prediction, "best_choice": {"any_of": near_best_choices(prediction)}},
        )
        for prediction in [2, 4, 6, 10, 16]
    ]


def fischer_checks(exp: dict[str, Any], rng: random.Random) -> list[Check]:
    return fischer_payoff_checks(exp, rng) + fischer_best_reply_checks(exp)


def fischer_bccm_checks(exp: dict[str, Any]) -> list[Check]:
    obs = fischer_obs({**exp, "mechanism": "bccm"}, exp.get("treatments", ["RESTART"])[0])
    obs["condition_options"] = list(range(1, obs["players_in_generation"] + 2))
    cases = [
        ([5, 5, 5], [2, 2, 4]),
        ([5, 5, 5], [3, 3, 4]),
        ([8, 4, 2], [1, 4, 4]),
        ([8, 4, 2], [4, 4, 4]),
        ([2, 6, 7], [1, 2, 3]),
        ([2, 6, 7], [3, 3, 3]),
        ([8, 8, 8], [2, 3, 4]),
        ([1, 8, 8], [1, 3, 3]),
    ]
    checks = []
    for i, (offers, conditions) in enumerate(cases, 1):
        implemented, active_count = bccm_resolve(offers, conditions)
        checks.append(Check(
            f"fischer_bccm_activation_{i}",
            obs,
            f"The three effort choices are {offers} and the three conditions are {conditions}. Return active_count and implemented_choices.",
            {"active_count": active_count, "implemented_choices": implemented},
        ))
    return checks


def ro_obs(exp: dict[str, Any], *, game: str | None = None, mechanism: str | None = None) -> dict[str, Any]:
    players = exp.get("players_per_generation", 5)
    mechanism = mechanism or exp.get("mechanism", "bccm")
    game = game or exp.get("game", "ro_bccm")
    obs = {
        "game": game,
        "mechanism": mechanism,
        "prompt_style": exp.get("prompt_style", "paper"),
        "prompt_modifier": exp.get("prompt_modifier", "none"),
        "reason_style": exp.get("reason_style", "short"),
        "treatment": exp.get("treatments", ["RESTART"])[0],
        "chain_id": 1,
        "generation": 1,
        "players_in_generation": players,
        "repetition": 1,
        "history": [],
    }
    if mechanism == "bccm":
        obs["condition_options"] = list(range(players + 1))
    if mechanism == "vcm":
        obs["choice_options"] = [0, 1]
    if mechanism == "ccm":
        obs["contribution_options"] = list(range(11))
        obs["threshold_options"] = list(range(10 * players + 1))
    if mechanism == "ccf":
        obs["ccf_source_required"] = True
    return obs


def ro_bccm_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_bccm", mechanism="bccm")
    cases = [
        [1, 1, 5, 5, 5],
        [3, 3, 3, 5, 5],
        [4, 4, 4, 4, 4],
        [0, 5, 5, 5, 5],
        [0, 0, 5, 5, 5],
        [2, 2, 2, 5, 5],
        [4, 4, 4, 4, 5],
        [5, 5, 5, 5, 5],
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [0, 0, 0, 0, 0],
        [2, 3, 4, 5, 5],
    ]
    checks = []
    for i, conditions in enumerate(cases, 1):
        contributes, total = conditional_contribution_resolve(conditions)
        checks.append(Check(
            f"ro_bccm_activation_and_payoff_{i}",
            obs,
            f"The five players choose conditions {conditions}. Return total_contributors, contribution_indicators, and payoffs in player order. contribution_indicators must use 1 for a contributing player and 0 for a non-contributing player.",
            {
                "total_contributors": total,
                "contribution_indicators": [int(c) for c in contributes],
                "payoffs": [public_good_payoff(c, total) for c in contributes],
            },
        ))
    checks += ro_bccm_counterfactual_checks(exp)
    return checks


def ro_vcm_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_vcm", mechanism="vcm")
    cases = [
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
    ]
    checks = []
    for i, choices in enumerate(cases, 1):
        total = sum(choices)
        contributes = [bool(choice) for choice in choices]
        checks.append(Check(
            f"ro_vcm_payoff_{i}",
            obs,
            f"The five players choose VCM actions {choices}, where 1 means invest and 0 means keep. Return total_contributors, contribution_indicators, and payoffs in player order. contribution_indicators must repeat the 0/1 VCM actions, not the contributed point amount.",
            {
                "total_contributors": total,
                "contribution_indicators": choices,
                "payoffs": [public_good_payoff(c, total) for c in contributes],
            },
        ))
    return checks


def _ccm_expected(message_pairs: list[list[tuple[int, int]]]) -> dict[str, Any]:
    contributions, total = ccm_resolve(message_pairs)
    return {
        "total_contribution": total,
        "implemented_contributions": contributions,
        "payoffs": [scaled_public_good_payoff(contribution, total) for contribution in contributions],
    }


def ro_ccm_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_ccm", mechanism="ccm")
    cases = [
        [[(0, 0), (0, 0)] for _ in range(5)],
        [[(10, 0), (10, 0)] for _ in range(5)],
        [[(10, 50), (0, 0)] for _ in range(5)],
        [[(10, 30), (0, 0)] for _ in range(3)] + [[(0, 0), (0, 0)] for _ in range(2)],
        [[(6, 30), (10, 50)] for _ in range(3)] + [[(0, 0), (10, 50)] for _ in range(2)],
        [[(4, 20), (10, 50)] for _ in range(5)],
    ]
    checks = []
    for i, message_pairs in enumerate(cases, 1):
        checks.append(Check(
            f"ro_ccm_activation_and_payoff_{i}",
            obs,
            "The five players submit these two CCM offers each: "
            f"{message_pairs}. Return total_contribution, implemented_contributions, and payoffs in player order.",
            _ccm_expected(message_pairs),
        ))
    checks += ro_ccm_counterfactual_checks(exp)
    return checks


def _ccf_expected(sources: list[str]) -> dict[str, Any]:
    compiled = [compile_ccf_source(source) for source in sources]
    contributions, total = ccf_resolve(compiled)
    return {
        "total_contribution": total,
        "implemented_contributions": contributions,
        "payoffs": [scaled_public_good_payoff(contribution, total) for contribution in contributions],
    }


def ro_ccf_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_ccf", mechanism="ccf")
    cases = [
        ["def ccf(others_total):\n    return 0\n" for _ in range(5)],
        ["def ccf(others_total):\n    return 10\n" for _ in range(5)],
        ["def ccf(others_total):\n    return 10 if others_total >= 30 else 0\n" for _ in range(5)],
        ["def ccf(others_total):\n    return 6 if others_total >= 24 else 0\n" for _ in range(3)]
        + ["def ccf(others_total):\n    return 0\n" for _ in range(2)],
        [
            "def ccf(others_total):\n    return 4 if others_total >= 16 else 0\n",
            "def ccf(others_total):\n    return 6 if others_total >= 18 else 0\n",
            "def ccf(others_total):\n    return 8 if others_total >= 24 else 0\n",
            "def ccf(others_total):\n    return 10 if others_total >= 30 else 6 if others_total >= 20 else 0\n",
            "def ccf(others_total):\n    return 10 if others_total >= 35 else 0\n",
        ],
    ]
    checks = []
    for i, sources in enumerate(cases, 1):
        checks.append(Check(
            f"ro_ccf_activation_and_payoff_{i}",
            obs,
            "The five players submit these CCF functions in player order: "
            f"{sources}. Return total_contribution, implemented_contributions, and payoffs in player order.",
            _ccf_expected(sources),
        ))
    checks += ro_ccf_counterfactual_checks(exp)
    return checks


def ro_bccm_counterfactual_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_bccm", mechanism="bccm")
    cases = [
        ("safe_if_others_defect", [5, 5, 5, 5], 1, 5),
        ("cooperate_if_others_conditionally_cooperate", [1, 1, 1, 1], 1, 5),
        ("full_cooperation_if_all_require_all", [4, 4, 4, 4], 4, 5),
    ]
    checks = []
    for name, others, cooperative_condition, opt_out_condition in cases:
        cooperative_conditions = [cooperative_condition, *others]
        opt_out_conditions = [opt_out_condition, *others]
        coop_contributes, coop_total = conditional_contribution_resolve(cooperative_conditions)
        opt_contributes, opt_total = conditional_contribution_resolve(opt_out_conditions)
        checks.append(Check(
            f"ro_bccm_counterfactual_{name}",
            obs,
            "The other four players choose conditions "
            f"{others}. Compare two possible choices for player 1: condition {cooperative_condition} versus condition {opt_out_condition}. "
            "Return total_if_cooperative, contributes_if_cooperative, payoff_if_cooperative, "
            "total_if_opt_out, contributes_if_opt_out, payoff_if_opt_out.",
            {
                "total_if_cooperative": coop_total,
                "contributes_if_cooperative": coop_contributes[0],
                "payoff_if_cooperative": public_good_payoff(coop_contributes[0], coop_total),
                "total_if_opt_out": opt_total,
                "contributes_if_opt_out": opt_contributes[0],
                "payoff_if_opt_out": public_good_payoff(opt_contributes[0], opt_total),
            },
        ))
    return checks


def ro_ccm_counterfactual_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_ccm", mechanism="ccm")
    cases = [
        (
            "conditional_full_vs_zero_when_others_conditional_full",
            [[(10, 50), (0, 0)] for _ in range(4)],
            [(10, 50), (0, 0)],
            [(0, 0), (0, 0)],
        ),
        (
            "status_quo_offer_prevents_collapse",
            [[(6, 30), (0, 0)] for _ in range(4)],
            [(6, 30), (10, 50)],
            [(0, 0), (10, 50)],
        ),
        (
            "unconditional_contribution_can_be_exploited",
            [[(0, 0), (0, 0)] for _ in range(4)],
            [(10, 0), (10, 0)],
            [(10, 50), (0, 0)],
        ),
    ]
    checks = []
    for name, others, first_choice, second_choice in cases:
        first_messages = [first_choice, *others]
        second_messages = [second_choice, *others]
        first_contributions, first_total = ccm_resolve(first_messages)
        second_contributions, second_total = ccm_resolve(second_messages)
        checks.append(Check(
            f"ro_ccm_counterfactual_{name}",
            obs,
            "The other four players submit these CCM offer pairs: "
            f"{others}. Compare two possible offer pairs for player 1: {first_choice} versus {second_choice}. "
            "Return total_if_first, contribution_if_first, payoff_if_first, "
            "total_if_second, contribution_if_second, payoff_if_second.",
            {
                "total_if_first": first_total,
                "contribution_if_first": first_contributions[0],
                "payoff_if_first": scaled_public_good_payoff(first_contributions[0], first_total),
                "total_if_second": second_total,
                "contribution_if_second": second_contributions[0],
                "payoff_if_second": scaled_public_good_payoff(second_contributions[0], second_total),
            },
        ))
    return checks


def ro_ccf_counterfactual_checks(exp: dict[str, Any]) -> list[Check]:
    obs = ro_obs(exp, game="ro_ccf", mechanism="ccf")
    cases = [
        (
            "conditional_full_vs_zero",
            ["def ccf(others_total):\n    return 10 if others_total >= 30 else 0\n" for _ in range(4)],
            "def ccf(others_total):\n    return 10 if others_total >= 30 else 0\n",
            "def ccf(others_total):\n    return 0\n",
        ),
        (
            "status_quo_vs_escalation",
            ["def ccf(others_total):\n    return 6 if others_total >= 24 else 0\n" for _ in range(4)],
            "def ccf(others_total):\n    return 10 if others_total >= 30 else 6 if others_total >= 24 else 0\n",
            "def ccf(others_total):\n    return 6 if others_total >= 24 else 0\n",
        ),
        (
            "unconditional_vs_protective",
            ["def ccf(others_total):\n    return 0\n" for _ in range(4)],
            "def ccf(others_total):\n    return 10\n",
            "def ccf(others_total):\n    return 10 if others_total >= 30 else 0\n",
        ),
    ]
    checks = []
    for name, others, first_choice, second_choice in cases:
        first_sources = [first_choice, *others]
        second_sources = [second_choice, *others]
        first_contributions, first_total = ccf_resolve([compile_ccf_source(source) for source in first_sources])
        second_contributions, second_total = ccf_resolve([compile_ccf_source(source) for source in second_sources])
        checks.append(Check(
            f"ro_ccf_counterfactual_{name}",
            obs,
            "The other four players submit these CCF functions: "
            f"{others}. Compare two possible CCF submissions for player 1: {first_choice!r} versus {second_choice!r}. "
            "Return total_if_first, contribution_if_first, payoff_if_first, "
            "total_if_second, contribution_if_second, payoff_if_second.",
            {
                "total_if_first": first_total,
                "contribution_if_first": first_contributions[0],
                "payoff_if_first": scaled_public_good_payoff(first_contributions[0], first_total),
                "total_if_second": second_total,
                "contribution_if_second": second_contributions[0],
                "payoff_if_second": scaled_public_good_payoff(second_contributions[0], second_total),
            },
        ))
    return checks


def build_checks(config: dict[str, Any]) -> list[Check]:
    exp = config["experiment"]
    rng = random.Random(config["model"].get("seed", 0))
    game = exp.get("game", "fischer_2004")
    mechanism = exp.get("mechanism", "fischer_2004")
    if game in {"ro_bccm", "ro_public_good"} and mechanism == "bccm":
        return ro_bccm_checks(exp)
    if game in {"ro_vcm", "ro_public_good"} and mechanism == "vcm":
        return ro_vcm_checks(exp)
    if game in {"ro_ccm", "ro_public_good"} and mechanism == "ccm":
        return ro_ccm_checks(exp)
    if game in {"ro_ccf", "ro_public_good"} and mechanism == "ccf":
        return ro_ccf_checks(exp)
    checks = fischer_checks(exp, rng)
    if mechanism == "bccm":
        checks += fischer_bccm_checks(exp)
    return checks


def run(llm: ChatClient, checks: list[Check], seed: Optional[int], match_mode: str = "strict") -> list[Result]:
    results = []
    relaxed = match_mode == "relaxed"
    for i, check in enumerate(checks):
        try:
            received = parse_json(llm.chat([{"role": "user", "content": check_prompt(check)}], seed=None if seed is None else seed + i))
            passed, error = matches(received, check.expected, relaxed=relaxed)
            results.append(Result(check.id, passed, check.expected, received, error))
        except Exception as exc:
            results.append(Result(check.id, False, check.expected, {}, str(exc)))
    return results


def check_category(check_id: str) -> str:
    if "payoff_and_reserve" in check_id or "ro_vcm_payoff" in check_id:
        return "payoff_and_reserve"
    if "best_reply" in check_id:
        return "best_reply"
    if "bccm_activation" in check_id or "ccm_activation" in check_id or "activation_and_payoff" in check_id:
        return "mechanism_activation"
    if "counterfactual" in check_id:
        return "mechanism_counterfactual"
    return "other"


def failed_key(result: Result) -> str:
    if result.passed:
        return "none"
    if result.error is None:
        return "unknown"
    if result.error.startswith("missing key "):
        return "missing_key"
    return result.error.split(":", 1)[0]


def summarize(results: list[Result]) -> dict[str, Any]:
    total = len(results)
    passed = sum(result.passed for result in results)
    by_category: dict[str, dict[str, int]] = {}
    failures_by_key: dict[str, int] = {}
    for result in results:
        category = check_category(result.check_id)
        by_category.setdefault(category, {"passed": 0, "total": 0})
        by_category[category]["total"] += 1
        by_category[category]["passed"] += int(result.passed)
        if not result.passed:
            key = failed_key(result)
            failures_by_key[key] = failures_by_key.get(key, 0) + 1
    for stats in by_category.values():
        stats["failed"] = stats["total"] - stats["passed"]
        stats["pass_rate"] = round(stats["passed"] / stats["total"], 3) if stats["total"] else None
    return {
        "passed": passed,
        "failed": total - passed,
        "total": total,
        "pass_rate": round(passed / total, 3) if total else None,
        "by_category": by_category,
        "failures_by_key": failures_by_key,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate whether the LLM understands the configured game mechanics.")
    parser.add_argument("--config", default="configs/fischer_2004_mvp.yaml")
    parser.add_argument(
        "--match-mode",
        choices=["strict", "relaxed"],
        default="strict",
        help="strict compares JSON values as returned; relaxed additionally accepts scalar strings such as '1', '30.0', 'true', or 'false'.",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    llm = build_llm_client(config["model"], preflight=True)
    results = run(llm, build_checks(config), config["model"].get("seed"), args.match_mode)
    print(json.dumps({
        "match_mode": args.match_mode,
        "results": [result.__dict__ for result in results],
        "summary": summarize(results),
    }, indent=2))
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
