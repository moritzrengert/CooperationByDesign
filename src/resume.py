"""Explicit, fail-closed reuse of complete independent groups, never partial state."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import yaml


def scientific_config(config):
    config = {section: dict(config[section]) for section in ("model", "experiment")}
    for key in ("base_url", "timeout", "api_key", "api_key_env"):
        config["model"].pop(key, None)
    for key in ("output_path", "resume_from", "serving_provenance",
                "parallel_players", "player_workers", "chain_workers"):
        config["experiment"].pop(key, None)
    return config


def load_groups(runner):
    if not runner.resume_from:
        return {}, None
    source = Path(runner.resume_from)
    if source.resolve() == runner.output_path.resolve():
        raise ValueError("Resume must write a new output, not overwrite its source")
    metadata = json.loads((source.parent / "run_metadata.json").read_text())
    old_config = source.parent / Path(metadata["config"]["copied_path"]).name
    if hashlib.sha256(old_config.read_bytes()).hexdigest() != metadata["config"]["sha256"]:
        raise ValueError("Resume source config hash mismatch")
    if runner.config_path is None or scientific_config(yaml.safe_load(old_config.read_text())) != scientific_config(yaml.safe_load(runner.config_path.read_text())):
        raise ValueError("Resume scientific configuration mismatch")
    groups = defaultdict(list)
    tasks = {(rep, treatment.value, chain) for rep, treatment, chain in runner._chain_tasks()}
    raw = source.read_bytes()
    lines = raw.splitlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # An interrupted append may leave only its final line truncated.
            if index == len(lines) - 1 and not raw.endswith(b"\n"):
                break
            raise ValueError("Corrupt non-tail resume row") from None
        key = (row["repetition"], row["treatment"], row["chain_id"])
        if key not in tasks:
            raise ValueError("Resume row has an unexpected group")
        if any(row.get(k) != v for k, v in {**runner.meta, **runner.fixed_meta}.items()):
            raise ValueError("Resume row metadata mismatch")
        if row["effective_seed"] != runner.effective_seed(key[0], key[2], row["generation"], row["player"]):
            raise ValueError("Resume row seed mismatch")
        groups[key].append(row)
    expected = {(g, p) for g in range(1, runner.generations + 1) for p in range(1, runner.players + 1)}
    complete = {}
    for key, rows in groups.items():
        ids = [(r["generation"], r["player"]) for r in rows]
        if len(set(ids)) != len(ids) or not set(ids) <= expected:
            raise ValueError("Duplicate or out-of-range resume row")
        if set(ids) == expected:
            complete[key] = rows
    provenance = {"source": str(source.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
                  "source_metadata": metadata, "complete_groups": [list(k) for k in complete],
                  "discarded_partial_rows": sum(len(v) for k, v in groups.items() if k not in complete)}
    return complete, provenance
