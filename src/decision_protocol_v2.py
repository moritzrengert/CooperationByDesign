"""Opt-in decision protocol for corrected experiments.

The frozen E021 manifests continue to use ``LLMAgent`` and
``OpenAICompatibleClient``. A corrected run must explicitly construct these
v2 classes and record that choice in its experiment manifest.
"""

from __future__ import annotations

import json
from typing import Any

from src.agents import LLMAgent
from src.llm import ChatResponse, OpenAICompatibleClient, _QWEN_THINKING_STOP, _load_tokenizer, _without_none


def _integer(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be a JSON integer")
    return value


def _flat_ccm_action(action: dict[str, Any], offer_count: int) -> dict[str, Any]:
    flat = dict(action)
    keys = ("contribution_1", "threshold_1", "contribution_2", "threshold_2")[:2 * offer_count]
    if all(key in action for key in keys):
        if any(key in action for key in ("offers", "offer_1", "offer_2")):
            raise ValueError("Ambiguous CCM action: flat and nested offers")
        return flat
    if any(key in action for key in keys):
        raise ValueError("Incomplete flat CCM action")
    if "offers" in action:
        if any(key in action for key in ("offer_1", "offer_2")):
            raise ValueError("Ambiguous CCM action: multiple nested forms")
        offers = action["offers"]
        if not isinstance(offers, list) or len(offers) != offer_count:
            raise ValueError("CCM offers must contain exactly the required offer count")
    else:
        named = ("offer_1", "offer_2")[:offer_count]
        if not all(key in action for key in named):
            raise ValueError("Missing required CCM offers")
        offers = [action[key] for key in named]
    for index, offer in enumerate(offers, 1):
        if not isinstance(offer, dict) or set(offer) != {"contribution", "threshold"}:
            raise ValueError("Each CCM offer needs explicit contribution and threshold")
        flat[f"contribution_{index}"] = _integer(offer["contribution"], "contribution")
        flat[f"threshold_{index}"] = _integer(offer["threshold"], "threshold")
    return flat


def parse_final_action(raw: str, observation: dict[str, Any]) -> dict[str, Any]:
    """Accept one complete standalone JSON object with explicit mechanism fields."""
    try:
        action = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Final action must be one complete JSON object") from exc
    if not isinstance(action, dict):
        raise ValueError("Final action must be a JSON object")
    if "contribution_options" in observation:
        offer_count = int(observation.get("offer_count", 2))
        if offer_count not in (1, 2):
            raise ValueError("Unsupported CCM offer count")
        action = _flat_ccm_action(action, offer_count)
        required = ("contribution_1", "threshold_1", "contribution_2", "threshold_2")[:2 * offer_count]
    elif "condition_options" in observation:
        required = ("condition",)
    else:
        required = ("choice",)
    if "prediction_options" in observation:
        required = (*required, "prediction")
    for field in required:
        if field not in action:
            raise ValueError(f"Missing required final action field: {field}")
        _integer(action[field], field)
    if observation.get("ccf_source_required") and not str(action.get("ccf_source") or "").strip():
        raise ValueError("Missing required CCF source")
    action["_parser_mode"] = "strict_final_v2"
    return action


class StrictFinalActionAgent(LLMAgent):
    """An agent whose final action cannot come from discussion text."""

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        try:
            value = json.loads(text.strip())
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Response is not standalone JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("Response is not a JSON object")
        return value

    @classmethod
    def _decision_candidates(cls, parse_text: str, raw_response: str, observation: dict) -> list[dict]:
        try:
            return [parse_final_action(parse_text, observation)]
        except ValueError as exc:
            snippet = raw_response[:1200].replace("\n", "\\n")
            raise ValueError(f"{exc} | raw_response={snippet!r}") from exc


def _complete_json_for_schema(content: str, schema: dict[str, Any] | None) -> bool:
    try:
        value = json.loads(content.strip())
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(value, dict):
        return False
    if not schema:
        return True
    branches = schema.get("anyOf") or [schema]
    for branch in branches:
        if not all(field in value for field in branch.get("required", [])):
            continue
        properties = branch.get("properties", {})
        valid = True
        for key, item in value.items():
            spec = properties.get(key, {})
            if spec.get("type") == "integer" and type(item) is not int:
                valid = False
            if spec.get("type") == "string" and not isinstance(item, str):
                valid = False
            if "enum" in spec and item not in spec["enum"]:
                valid = False
            if type(item) is int and (item < spec.get("minimum", item) or item > spec.get("maximum", item)):
                valid = False
        if valid:
            return True
    return False


def _pass_record(data: dict[str, Any], *, content: str, finish_reason: object) -> dict[str, Any]:
    usage = data.get("usage") or {}
    def observed(name: str) -> int | None:
        value = usage.get(name)
        return None if value is None else int(value)
    return {
        "content": content,
        "finish_reason": finish_reason,
        "input_tokens": observed("prompt_tokens"),
        "output_tokens": observed("completion_tokens"),
        "total_tokens": observed("total_tokens"),
        "response_id": data.get("id"),
    }


def _known_sum(left: int | None, right: int | None) -> int | None:
    return None if left is None or right is None else left + right


class VerifiedThinkingClient(OpenAICompatibleClient):
    """Keep a valid first answer; log both passes when continuation is needed."""

    def _thinking_budget_chat(
        self, messages: list[dict[str, str]], seed: int | None,
        response_format: str | None, include_thinking: bool, think: bool | None,
        json_schema: dict[str, Any] | None,
    ) -> str | ChatResponse:
        self._validate_thinking_budget()
        payload = _without_none({
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "seed": self.seed if seed is None else seed, "max_tokens": self.thinking_budget,
        })
        if response_format == "json" and self.json_response_format:
            payload["response_format"] = self._json_response_format_payload(json_schema)
        if think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": think}
        if self.extra_body:
            payload.update(self.extra_body)
        first_response = self._request("post", "/chat/completions", json=payload, timeout=self.timeout)
        first_data = first_response.json()
        first = self._parse_chat_json(first_data, getattr(first_response, "_llm_pgg_api_usage", None))
        first_finish = first_data["choices"][0].get("finish_reason")
        first_record = _pass_record(first_data, content=first.content, finish_reason=first_finish)
        if _complete_json_for_schema(first.content, json_schema):
            usage = {"protocol_version": "v2", "selected_pass": "first", "first_pass": first_record,
                     "continuation": None, "input_tokens": first_record["input_tokens"],
                     "output_tokens": first_record["output_tokens"], "total_tokens": first_record["total_tokens"]}
            result = ChatResponse(first.content, first.thinking, usage)
            return result if include_thinking else result.content

        reasoning = (first.thinking or "").strip("\n") + _QWEN_THINKING_STOP
        tokenizer = _load_tokenizer(str(self.tokenizer_name_or_path))
        remaining = int(self.max_tokens) - len(tokenizer.encode(reasoning, add_special_tokens=False))
        if remaining <= 0:
            raise RuntimeError("Thinking continuation has no final-answer budget")
        continued_messages = [*messages, {"role": "assistant", "content": f"<think>\n{reasoning}\n</think>\n\n"}]
        try:
            prompt = tokenizer.apply_chat_template(continued_messages, tokenize=False, continue_final_message=True)
        except ValueError as exc:
            if "continue_final_message is set" not in str(exc):
                raise
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt = f"{prompt}{reasoning}\n</think>\n\n" if str(prompt).rstrip().endswith("<think>") else f"{prompt}<think>\n{reasoning}\n</think>\n\n"
        completion_payload = _without_none({
            "model": self.model, "prompt": prompt, "temperature": self.temperature,
            "seed": self.seed if seed is None else seed, "max_tokens": remaining,
        })
        if response_format == "json" and self.json_response_format:
            completion_payload["response_format"] = self._json_response_format_payload(json_schema)
        if self.extra_body:
            completion_payload.update({key: value for key, value in self.extra_body.items() if key != "chat_template_kwargs"})
        try:
            second_response = self._request("post", "/completions", json=completion_payload, timeout=self.timeout)
        except RuntimeError:
            if response_format != "json" or not self.json_response_format or not self.response_format_fallback:
                raise
            completion_payload.pop("response_format", None)
            second_response = self._request("post", "/completions", json=completion_payload, timeout=self.timeout)
        second_data = second_response.json()
        try:
            choice = second_data["choices"][0]
            content = "" if choice.get("text") is None else str(choice["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Thinking continuation has no completion text") from exc
        second_record = _pass_record(second_data, content=content, finish_reason=choice.get("finish_reason"))
        usage = {"protocol_version": "v2", "selected_pass": "continuation", "first_pass": first_record,
                 "continuation": second_record,
                 "input_tokens": _known_sum(first_record["input_tokens"], second_record["input_tokens"]),
                 "output_tokens": _known_sum(first_record["output_tokens"], second_record["output_tokens"]),
                 "total_tokens": _known_sum(first_record["total_tokens"], second_record["total_tokens"])}
        result = ChatResponse(content, first.thinking, usage)
        return result if include_thinking else result.content
