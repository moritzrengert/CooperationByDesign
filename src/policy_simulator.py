from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from src.games.ro_public_good import RO_PERIODS, public_good_payoff
from src.mechanisms.ccm import ccm_resolve
from src.mechanisms.ro_display import previous_period_for_prompt, rows_in_player_view


PARTNER_POLICIES = {"same_policy", "always_zero", "always_max"}
HORIZONS = {"one_period", "remaining_game"}


def _action_schema(mechanism: str) -> dict[str, Any]:
    if mechanism == "vcm":
        return {
            "type": "object",
            "properties": {"choice": {"type": "integer", "minimum": 0, "maximum": 10}},
            "required": ["choice"],
            "additionalProperties": False,
        }
    offer_count = 2 if mechanism == "ccm" else 1
    return {
        "type": "object",
        "properties": {
            "offers": {
                "type": "array",
                "minItems": offer_count,
                "maxItems": offer_count,
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": "integer", "minimum": 0, "maximum": 50},
                },
            }
        },
        "required": ["offers"],
        "additionalProperties": False,
    }


def _condition_schema() -> dict[str, Any]:
    return {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["peer_count_at_least"]},
                    "contribution": {"type": "integer", "minimum": 0, "maximum": 10},
                    "count": {"type": "integer", "minimum": 0, "maximum": 4},
                },
                "required": ["metric", "contribution", "count"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["previous_total_at_least"]},
                    "total": {"type": "integer", "minimum": 0, "maximum": 50},
                },
                "required": ["metric", "total"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["period_at_least"]},
                    "period": {"type": "integer", "minimum": 1, "maximum": RO_PERIODS},
                },
                "required": ["metric", "period"],
                "additionalProperties": False,
            },
        ]
    }


def _validate_action(action: object, mechanism: str) -> dict[str, Any]:
    if not isinstance(action, dict):
        raise ValueError("each policy action must be an object")
    if mechanism == "vcm":
        if set(action) != {"choice"}:
            raise ValueError("VCM actions must contain only choice")
        choice = action["choice"]
        if isinstance(choice, bool) or not isinstance(choice, int) or not 0 <= choice <= 10:
            raise ValueError("VCM choice must be an integer from 0 to 10")
        return {"choice": choice}

    if set(action) != {"offers"}:
        raise ValueError("SCCM/CCM actions must contain only offers")
    expected = 2 if mechanism == "ccm" else 1
    offers = action["offers"]
    if not isinstance(offers, list) or len(offers) != expected:
        raise ValueError(f"{mechanism.upper()} actions require exactly {expected} offer(s)")
    normalized = []
    for pair in offers:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in pair)
            or not 0 <= pair[0] <= 10
            or not 0 <= pair[1] <= 50
        ):
            raise ValueError("offers must be [contribution, threshold] integer pairs in the permitted ranges")
        normalized.append([pair[0], pair[1]])
    return {"offers": normalized}


def _validate_policy(policy: object, mechanism: str) -> dict[str, Any]:
    if not isinstance(policy, dict):
        raise ValueError("simulator_policy must be an object")
    required = {"description", "first_period_action", "condition", "if_true_action", "if_false_action"}
    if set(policy) != required:
        raise ValueError(f"simulator_policy fields must be exactly {sorted(required)}")
    description = policy["description"]
    if not isinstance(description, str) or not description.strip() or len(description) > 600:
        raise ValueError("policy description must be a non-empty string of at most 600 characters")
    condition = policy["condition"]
    if not isinstance(condition, dict):
        raise ValueError("policy condition must be an object")
    metric = condition.get("metric")
    if metric == "peer_count_at_least":
        if set(condition) != {"metric", "contribution", "count"}:
            raise ValueError("peer-count condition requires metric, contribution, and count")
        contribution, count = condition["contribution"], condition["count"]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (contribution, count)):
            raise ValueError("peer-count condition values must be integers")
        if not 0 <= contribution <= 10 or not 0 <= count <= 4:
            raise ValueError("peer-count condition is outside the permitted range")
    elif metric == "previous_total_at_least":
        if set(condition) != {"metric", "total"} or isinstance(condition.get("total"), bool) or not isinstance(condition.get("total"), int):
            raise ValueError("previous-total condition requires one integer total")
        if not 0 <= condition["total"] <= 50:
            raise ValueError("previous total must be from 0 to 50")
    elif metric == "period_at_least":
        if set(condition) != {"metric", "period"} or isinstance(condition.get("period"), bool) or not isinstance(condition.get("period"), int):
            raise ValueError("period condition requires one integer period")
        if not 1 <= condition["period"] <= RO_PERIODS:
            raise ValueError(f"period must be from 1 to {RO_PERIODS}")
    else:
        raise ValueError("unsupported policy condition metric")

    return {
        "description": description.strip(),
        "first_period_action": _validate_action(policy["first_period_action"], mechanism),
        "condition": dict(condition),
        "if_true_action": _validate_action(policy["if_true_action"], mechanism),
        "if_false_action": _validate_action(policy["if_false_action"], mechanism),
    }


def _condition_met(condition: dict[str, Any], previous: list[int], player: int, period: int) -> bool:
    metric = condition["metric"]
    if metric == "peer_count_at_least":
        peers = previous[:player] + previous[player + 1 :]
        return sum(value >= condition["contribution"] for value in peers) >= condition["count"]
    if metric == "previous_total_at_least":
        return sum(previous) >= condition["total"]
    return period >= condition["period"]


def _policy_action(policy: dict[str, Any], previous: list[int] | None, player: int, period: int) -> dict[str, Any]:
    if previous is None:
        return policy["first_period_action"]
    key = "if_true_action" if _condition_met(policy["condition"], previous, player, period) else "if_false_action"
    return policy[key]


def _fixed_action(kind: str, mechanism: str) -> dict[str, Any]:
    contribution = 10 if kind == "always_max" else 0
    if mechanism == "vcm":
        return {"choice": contribution}
    count = 2 if mechanism == "ccm" else 1
    return {"offers": [[contribution, 0] for _ in range(count)]}


def _resolve(actions: list[dict[str, Any]], mechanism: str) -> tuple[list[int], int]:
    if mechanism == "vcm":
        contributions = [action["choice"] for action in actions]
        return contributions, sum(contributions)
    profiles = [[tuple(pair) for pair in action["offers"]] for action in actions]
    return ccm_resolve(profiles)


def _previous_visible_contributions(observation: dict[str, Any]) -> list[int] | None:
    previous = previous_period_for_prompt(observation.get("history", []))
    if previous is None:
        return None
    _, rows = previous
    ordered = rows_in_player_view(rows, observation.get("player"))
    return [int(row["implemented_contribution"]) for row in ordered]


def _compress_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for row in trace:
        signature = (row["implemented_contributions"], row["focal_payoff"], row["group_payoff"])
        if runs and runs[-1]["_signature"] == signature:
            runs[-1]["end_period"] = row["period"]
            continue
        runs.append({
            "start_period": row["period"],
            "end_period": row["period"],
            "implemented_contributions": row["implemented_contributions"],
            "focal_payoff": row["focal_payoff"],
            "group_payoff": row["group_payoff"],
            "_signature": signature,
        })
    for run in runs:
        del run["_signature"]
    return runs


@dataclass(frozen=True)
class PolicySimulatorComponent:
    name: ClassVar[str] = "policy_simulator"
    enabled: bool = False
    max_queries_per_decision: int = 4
    horizon: str = "remaining_game"

    @classmethod
    def from_config(cls, config: Optional[dict[str, Any]]) -> "PolicySimulatorComponent":
        config = config or {}
        if not isinstance(config, dict):
            raise ValueError("agent_components.policy_simulator must be a mapping")
        unknown = set(config) - {"enabled", "max_queries_per_decision", "horizon"}
        if unknown:
            raise ValueError(f"Unknown policy simulator settings: {sorted(unknown)}")
        enabled = config.get("enabled", False)
        limit = config.get("max_queries_per_decision", 4)
        horizon = config.get("horizon", "remaining_game")
        if not isinstance(enabled, bool):
            raise ValueError("agent_components.policy_simulator.enabled must be a boolean")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("policy simulator query limit must be a positive integer")
        if horizon not in HORIZONS:
            raise ValueError(f"policy simulator horizon must be one of {sorted(HORIZONS)}")
        return cls(enabled=enabled, max_queries_per_decision=limit, horizon=horizon)

    def configuration(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "max_queries_per_decision": self.max_queries_per_decision, "horizon": self.horizon}

    def metadata(self) -> dict[str, Any]:
        return {
            "policy_simulator_enabled": self.enabled,
            "policy_simulator_max_queries_per_decision": self.max_queries_per_decision,
            "policy_simulator_horizon": self.horizon,
        }

    def initial_state(self) -> None:
        return None

    def augment_prompt(self, prompt: str, state: None) -> str:
        del state
        horizon_text = "only the current hypothetical period" if self.horizon == "one_period" else "every remaining period through period 60"
        return f"""{prompt}

Private policy simulator

You may evaluate a deterministic, history-dependent policy against four explicitly hypothetical partners. This tool
does not infer or reveal the policies or fixed-player status of your actual partners. It evaluates {horizon_text},
starting from the previous-period contributions displayed on your current screen. Policies can react to (a) how many
peers met a contribution level last period, (b) last period's group total, or (c) the current period number.

To query, set "policy_simulator_action":"query". Provide "simulator_policy" with a short description,
"first_period_action", one "condition", "if_true_action", and "if_false_action". An action is {{"choice":c}}
in VCM or {{"offers":[[c,t]]}} in SCCM or {{"offers":[[c1,t1],[c2,t2]]}} in CCM. Provide exactly four
"simulator_other_players" entries, each one of "same_policy", "always_zero", or "always_max", in displayed
player order. The explicit rule fields are binding; the description is logged only for interpretation.

For a final real-game decision set "policy_simulator_action":"submit", "simulator_policy":null, and
"simulator_other_players":null, then provide the normal decision fields. You may make at most
{self.max_queries_per_decision} queries. Results are private and never bind your real current or future actions.
"""

    def augment_schema(self, schema: dict[str, Any], observation: dict[str, Any]) -> None:
        mechanism = str(observation.get("mechanism", "")).removeprefix("ro_")
        action = _action_schema(mechanism)
        policy = {
            "type": "object",
            "properties": {
                "description": {"type": "string", "minLength": 1, "maxLength": 600},
                "first_period_action": action,
                "condition": _condition_schema(),
                "if_true_action": action,
                "if_false_action": action,
            },
            "required": ["description", "first_period_action", "condition", "if_true_action", "if_false_action"],
            "additionalProperties": False,
        }
        final_schema = copy.deepcopy(schema)
        final_schema["properties"]["policy_simulator_action"] = {"type": "string", "enum": ["submit"]}
        final_schema["properties"]["simulator_policy"] = {"type": "null"}
        final_schema["properties"]["simulator_other_players"] = {"type": "null"}
        final_schema["required"] += ["policy_simulator_action", "simulator_policy", "simulator_other_players"]
        query_schema = {
            "type": "object",
            "properties": {
                "policy_simulator_action": {"type": "string", "enum": ["query"]},
                "simulator_policy": policy,
                "simulator_other_players": {
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(PARTNER_POLICIES)},
                    "minItems": 4,
                    "maxItems": 4,
                },
            },
            "required": ["policy_simulator_action", "simulator_policy", "simulator_other_players"],
            "additionalProperties": False,
        }
        schema.clear()
        schema["anyOf"] = [final_schema, query_schema]

    def query(self, parsed: dict[str, Any], observation: dict[str, Any], query_number: int) -> tuple[str, dict[str, Any]]:
        mechanism = str(observation.get("mechanism", "")).removeprefix("ro_")
        if mechanism not in {"vcm", "sccm", "ccm"}:
            raise ValueError("policy simulator supports only VCM, SCCM, and CCM")
        policy = _validate_policy(parsed.get("simulator_policy"), mechanism)
        partners = parsed.get("simulator_other_players")
        if not isinstance(partners, list) or len(partners) != 4 or any(item not in PARTNER_POLICIES for item in partners):
            raise ValueError("simulator_other_players must contain four supported hypothetical policies")

        start_period = int(observation.get("period_number", observation.get("generation", 1)))
        periods = 1 if self.horizon == "one_period" else RO_PERIODS - start_period + 1
        previous = _previous_visible_contributions(observation)
        player_kinds = ["same_policy", *partners]
        trace = []
        for period in range(start_period, start_period + periods):
            actions = [
                _policy_action(policy, previous, player, period)
                if kind == "same_policy"
                else _fixed_action(kind, mechanism)
                for player, kind in enumerate(player_kinds)
            ]
            contributions, total = _resolve(actions, mechanism)
            payoffs = [public_good_payoff(value, total) for value in contributions]
            trace.append({
                "period": period,
                "implemented_contributions": contributions,
                "focal_payoff": payoffs[0],
                "group_payoff": sum(payoffs),
            })
            previous = contributions

        canonical = json.dumps(policy, sort_keys=True, separators=(",", ":"))
        result = {
            "query_number": query_number,
            "status": "accepted",
            "horizon_mode": self.horizon,
            "start_period": start_period,
            "simulated_periods": periods,
            "simulator_policy": policy,
            "policy_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "simulator_other_players": partners,
            "first_prescribed_action": _policy_action(policy, _previous_visible_contributions(observation), 0, start_period),
            "mean_focal_payoff": sum(row["focal_payoff"] for row in trace) / periods,
            "mean_group_payoff": sum(row["group_payoff"] for row in trace) / periods,
            "mean_focal_contribution": sum(row["implemented_contributions"][0] for row in trace) / periods,
            "mean_group_contribution": sum(sum(row["implemented_contributions"]) for row in trace) / periods,
            "trajectory_runs": _compress_trace(trace),
        }
        feedback_view = {key: value for key, value in result.items() if key not in {"simulator_policy", "trajectory_runs"}}
        feedback_view["trajectory_runs"] = result["trajectory_runs"][:8]
        if len(result["trajectory_runs"]) > 8:
            feedback_view["trajectory_runs_omitted"] = len(result["trajectory_runs"]) - 8
        feedback = (
            "Policy simulator result (private; conditional on the explicitly specified hypothetical policies, not a "
            "prediction of actual partners): " + json.dumps(feedback_view, separators=(",", ":"))
        )
        return feedback, result

    def rejected_query(self, parsed: dict[str, Any], query_number: int, error: ValueError) -> tuple[str, dict[str, Any]]:
        result = {
            "query_number": query_number,
            "status": "rejected",
            "horizon_mode": self.horizon,
            "simulator_policy": parsed.get("simulator_policy"),
            "simulator_other_players": parsed.get("simulator_other_players"),
            "error": str(error),
        }
        return "Policy simulator request rejected (private): " + json.dumps(result, separators=(",", ":")), result

    def output(self, parsed: dict[str, Any]) -> object:
        return parsed.get("_policy_simulator_queries", [])

    def update(self, state: None, submitted: object) -> tuple[None, dict[str, Any]]:
        queries = submitted if isinstance(submitted, list) else []
        return state, self.active_log(queries)

    def inactive_log(self) -> dict[str, Any]:
        return {
            "policy_simulator_queries": [],
            "policy_simulator_query_count": 0,
            "policy_simulator_budget_exhausted": False,
        }

    def active_log(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "policy_simulator_queries": queries,
            "policy_simulator_query_count": len(queries),
            "policy_simulator_budget_exhausted": len(queries) >= self.max_queries_per_decision,
        }
