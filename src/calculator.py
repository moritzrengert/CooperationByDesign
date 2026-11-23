import copy
import json
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from src.games.ro_public_good import public_good_payoff
from src.mechanisms.ccm import ccm_resolve


@dataclass(frozen=True)
class CalculatorComponent:
    name: ClassVar[str] = "calculator"
    enabled: bool = False
    max_queries_per_decision: int = 4

    @classmethod
    def from_config(cls, config: Optional[dict[str, Any]]) -> "CalculatorComponent":
        config = config or {}
        if not isinstance(config, dict):
            raise ValueError("agent_components.calculator must be a mapping.")
        unknown = set(config) - {"enabled", "max_queries_per_decision"}
        if unknown:
            raise ValueError(f"Unknown calculator settings: {sorted(unknown)}")
        enabled = config.get("enabled", False)
        limit = config.get("max_queries_per_decision", 4)
        if not isinstance(enabled, bool):
            raise ValueError("agent_components.calculator.enabled must be a boolean.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("agent_components.calculator.max_queries_per_decision must be a positive integer.")
        return cls(enabled=enabled, max_queries_per_decision=limit)

    def configuration(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "max_queries_per_decision": self.max_queries_per_decision}

    def metadata(self) -> dict[str, Any]:
        return {
            "calculator_enabled": self.enabled,
            "calculator_max_queries_per_decision": self.max_queries_per_decision,
        }

    def initial_state(self) -> None:
        return None

    def augment_prompt(self, prompt: str, state: None) -> str:
        del state
        query_format = (
            '{"calculator_action":"query","calculator_profile":{"offers":[[[c1,t1],[c2,t2]],[[c1,t1],[c2,t2]],[[c1,t1],[c2,t2]],[[c1,t1],[c2,t2]],[[c1,t1],[c2,t2]]]}}'
            if '"contribution_2"' in prompt
            else '{"calculator_action":"query","calculator_profile":{"choices":[c1,c2,c3,c4,c5]}}'
            if '"choice"' in prompt
            else '{"calculator_action":"query","calculator_profile":{"offers":[[[c1,t1]],[[c1,t1]],[[c1,t1]],[[c1,t1]],[[c1,t1]]]}}'
        )
        return f"""{prompt}

Calculator access (private to this decision)

You may test a hypothetical complete profile before submitting. Use the previous-period profile already shown in the
prompt as your starting point; the calculator does not know current-period choices. A query must be JSON in exactly this
shape (all five players, integers only): {query_format}

For every [contribution, threshold] pair, contribution is 0--10 and threshold is 0--50. Do not use \"conditions\",
\"contributions\", prose, or markdown. For a final answer set \"calculator_action\":\"submit\" and
\"calculator_profile\":null, then provide the normal decision fields. You may make at most
{self.max_queries_per_decision} queries. Query results are private and are not part of the next period's history.
"""

    def augment_schema(self, schema: dict[str, Any], observation: dict[str, Any]) -> None:
        """Allow either one query-only object or one final decision object.

        A calculator request deliberately has no decision fields: it is a
        private counterfactual, not a submitted action.  Keeping it in the
        same required-field object as a final decision made valid requests
        impossible for schema-guided backends.
        """
        mechanism = str(observation.get("mechanism", "")).removeprefix("ro_")
        profile: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
        if mechanism == "vcm":
            profile["properties"]["choices"] = {
                "type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 10}, "minItems": 5, "maxItems": 5,
            }
        else:
            count = 2 if mechanism == "ccm" else 1
            profile["properties"]["offers"] = {
                "type": "array", "minItems": 5, "maxItems": 5,
                "items": {"type": "array", "minItems": count, "maxItems": count,
                          "items": {"type": "array", "minItems": 2, "maxItems": 2,
                                    "items": {"type": "integer"}}},
            }
        final_schema = copy.deepcopy(schema)
        final_schema["properties"]["calculator_action"] = {"type": "string", "enum": ["submit"]}
        final_schema["properties"]["calculator_profile"] = {"type": "null"}
        final_schema["required"] += ["calculator_action", "calculator_profile"]

        query_schema = {
            "type": "object",
            "properties": {
                "calculator_action": {"type": "string", "enum": ["query"]},
                "calculator_profile": profile,
            },
            "required": ["calculator_action", "calculator_profile"],
            "additionalProperties": False,
        }
        schema.clear()
        schema["anyOf"] = [final_schema, query_schema]

    def query(self, parsed: dict[str, Any], observation: dict[str, Any], query_number: int) -> tuple[str, dict[str, Any]]:
        profile = parsed.get("calculator_profile")
        if not isinstance(profile, dict):
            raise ValueError("calculator_profile is required for a query")
        mechanism = str(observation.get("mechanism", "")).removeprefix("ro_")
        if mechanism == "vcm":
            choices = profile.get("choices")
            if not isinstance(choices, list) or len(choices) != 5 or any(not isinstance(x, int) or not 0 <= x <= 10 for x in choices):
                raise ValueError("calculator choices must contain five integers from 0 to 10")
            implemented = choices[0]
            total = sum(choices)
        else:
            offers = profile.get("offers")
            count = 2 if mechanism == "ccm" else 1
            if offers is None and isinstance(profile.get("conditions"), list):
                conditions = profile["conditions"]
                contributions = profile.get("contributions")
                offers = []
                for index, condition_list in enumerate(conditions):
                    if not isinstance(condition_list, list):
                        break
                    if len(condition_list) == 2 * count:
                        values = condition_list
                    elif isinstance(contributions, list) and index < len(contributions):
                        contribution_list = contributions[index]
                        contribution_list = contribution_list if isinstance(contribution_list, list) else [contribution_list]
                        values = [x for pair in zip(contribution_list, condition_list) for x in pair]
                    else:
                        break
                    offers.append([values[offset:offset + 2] for offset in range(0, len(values), 2)])
            if not isinstance(offers, list) or len(offers) != 5:
                raise ValueError("calculator offers must contain five player profiles")
            pairs: list[list[tuple[int, int]]] = []
            for player_offers in offers:
                if not isinstance(player_offers, list) or len(player_offers) != count:
                    raise ValueError("calculator offer count does not match the mechanism")
                parsed_offers = []
                for pair in player_offers:
                    if (not isinstance(pair, list) or len(pair) != 2 or
                            any(not isinstance(x, int) for x in pair) or not 0 <= pair[0] <= 10 or not 0 <= pair[1] <= 50):
                        raise ValueError("calculator offers must be [contribution, threshold] integer pairs")
                    parsed_offers.append((pair[0], pair[1]))
                pairs.append(parsed_offers)
            contributions, total = ccm_resolve(pairs)
            implemented = contributions[0]
        result = {"query_number": query_number, "calculator_profile": profile,
                  "implemented_contribution": implemented,
                  "payoff": public_good_payoff(implemented, total)}
        feedback = "Calculator result (private): " + json.dumps(result, separators=(",", ":"))
        return feedback, result

    def rejected_query(self, parsed: dict[str, Any], query_number: int, error: ValueError) -> tuple[str, dict[str, Any]]:
        result = {
            "query_number": query_number,
            "calculator_profile": parsed.get("calculator_profile"),
            "status": "rejected",
            "error": str(error),
        }
        feedback = (
            "Calculator request rejected (private): "
            + json.dumps(result, separators=(",", ":"))
            + ". Submit valid JSON only; use calculator_profile.offers (or choices for VCM)."
        )
        return feedback, result

    def output(self, parsed: dict[str, Any]) -> object:
        return parsed.get("_calculator_queries", [])

    def update(self, state: None, submitted: object) -> tuple[None, dict[str, Any]]:
        return state, self.active_log(submitted if isinstance(submitted, list) else [])

    def inactive_log(self) -> dict[str, Any]:
        return {"calculator_queries": [], "calculator_query_count": 0, "calculator_budget_exhausted": False}

    def active_log(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        return {"calculator_queries": queries, "calculator_query_count": len(queries),
                "calculator_budget_exhausted": len(queries) >= self.max_queries_per_decision}
