from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.games.ro_public_good import RO_ENDOWMENT, RO_MPCR

from src.agents import LLMAgent

TREATMENT_ORDER = ["SLOW", "FAST", "RESTART"]
FISCHER_GAME = "fischer_2004"
RO_GAMES = {"ro_bccm", "ro_ccm", "ro_ccf", "ro_sccm", "ro_vcm", "ro_public_good"}
RO_MECHANISMS = {"bccm", "ccm", "ccf", "sccm", "vcm", "ro_bccm", "ro_ccm", "ro_ccf", "ro_sccm", "ro_vcm"}
SETUP_META_COLS = [
    "game",
    "mechanism",
    "prompt_style",
    "prompt_modifier",
    "reason_style",
    "show_generation",
    "fixed_count",
    "fixed_policy",
    "fixed_placement",
    "model_slug",
    "model",
    "temperature",
]
COOPERATION_LANGUAGE_PATTERN = re.compile(
    r"\b(?:cooperat\w*|mutual\w*|fair\w*|prosocial\w*|collective\w*|joint\w*|together|others?\s+also|participat\w*)\b",
    flags=re.IGNORECASE,
)


def _cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [col for col in cols if col in df.columns]


def setup_group_cols(df: pd.DataFrame) -> list[str]:
    cols = _cols(df, SETUP_META_COLS)
    return cols + (["treatment"] if "treatment" in df.columns else [])


def replicate_group_cols(df: pd.DataFrame) -> list[str]:
    return _cols(df, ["source_results_path", "run_label", *SETUP_META_COLS, "seed"])


def fischer_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["game"].eq(FISCHER_GAME)].copy() if "game" in df.columns else df.copy()


def ro_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    game = df["game"].isin(RO_GAMES) if "game" in df.columns else _bool_series(df)
    mechanism = df["mechanism"].astype(str).str.lower().isin(RO_MECHANISMS) if "mechanism" in df.columns else _bool_series(df)
    return df[game | mechanism].copy()


def validate_input_paths(input_paths: list[Path]) -> None:
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Input JSONL file(s) not found:\n  " + "\n  ".join(missing))


def default_result_label(path: Path) -> str:
    return path.parent.name if path.name == "results.jsonl" else path.stem


def _bool_series(df: pd.DataFrame, value: bool = False) -> pd.Series:
    return pd.Series(value, index=df.index, dtype="boolean")


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce") if column in df.columns else pd.Series(pd.NA, index=df.index)


def _is_bccm(df: pd.DataFrame) -> pd.Series:
    mechanism = df["mechanism"].astype(str).str.lower().eq("bccm") if "mechanism" in df.columns else _bool_series(df)
    game = df["game"].eq("ro_bccm") if "game" in df.columns else _bool_series(df)
    return mechanism | game


def _is_ccm(df: pd.DataFrame) -> pd.Series:
    mechanism = df["mechanism"].astype(str).str.lower().eq("ccm") if "mechanism" in df.columns else _bool_series(df)
    game = df["game"].eq("ro_ccm") if "game" in df.columns else _bool_series(df)
    return mechanism | game


def _is_sccm(df: pd.DataFrame) -> pd.Series:
    mechanism = df["mechanism"].astype(str).str.lower().eq("sccm") if "mechanism" in df.columns else _bool_series(df)
    game = df["game"].eq("ro_sccm") if "game" in df.columns else _bool_series(df)
    return mechanism | game


def _is_vcm(df: pd.DataFrame) -> pd.Series:
    mechanism = df["mechanism"].astype(str).str.lower().eq("vcm") if "mechanism" in df.columns else _bool_series(df)
    game = df["game"].eq("ro_vcm") if "game" in df.columns else _bool_series(df)
    return mechanism | game


def _is_ccf(df: pd.DataFrame) -> pd.Series:
    mechanism = df["mechanism"].astype(str).str.lower().eq("ccf") if "mechanism" in df.columns else _bool_series(df)
    game = df["game"].eq("ro_ccf") if "game" in df.columns else _bool_series(df)
    return mechanism | game


def _pct(series: pd.Series) -> float | pd.NA:
    valid = series.dropna()
    if valid.empty:
        return pd.NA
    return 100 * valid.astype(float).mean()


def _first_value(sub: pd.DataFrame, column: str, default: str = "") -> str:
    return str(sub[column].iloc[0]) if column in sub.columns and len(sub) else default


def _payoff_gap_noncontributors_minus_contributors(sub: pd.DataFrame) -> float | pd.NA:
    if not {"contributes", "payoff"}.issubset(sub.columns):
        return pd.NA
    contributors = sub[sub["contributes"].eq(True)]["payoff"]
    noncontributors = sub[sub["contributes"].eq(False)]["payoff"]
    if contributors.empty or noncontributors.empty:
        return pd.NA
    return noncontributors.mean() - contributors.mean()


def _full_cooperation_mask(sub: pd.DataFrame) -> pd.Series:
    mechanism = _first_value(sub, "mechanism").lower()
    if mechanism in {"ccm", "ccf"} and "total_contribution" in sub.columns:
        players = pd.to_numeric(sub.get("players_in_generation", 5), errors="coerce")
        return pd.to_numeric(sub["total_contribution"], errors="coerce").eq(10 * players)
    if "total_contributors" in sub.columns:
        players = pd.to_numeric(sub.get("players_in_generation", 5), errors="coerce")
        return pd.to_numeric(sub["total_contributors"], errors="coerce").eq(players)
    return pd.Series(pd.NA, index=sub.index)


def classify_behavior(row: pd.Series) -> str:
    if pd.isna(row.get("best_reply_to_prediction")):
        return "not_applicable"
    if row["choice"] < row["best_reply_to_prediction"]:
        return "intended_sacrifice"
    if row["choice"] > row["best_reply_to_prediction"]:
        return "intended_waste"
    return "intended_best_reply"


def classify_intention(row: pd.Series) -> str:
    if pd.isna(row.get("prediction")):
        return "not_applicable"
    predicted_average_other = row["prediction"] / 2
    if row["choice"] < predicted_average_other:
        return "intended_gift_giving"
    if row["choice"] > predicted_average_other:
        return "intended_free_riding"
    return "intended_consensus"


def classify_prediction(row: pd.Series) -> str:
    if pd.isna(row.get("prediction")) or pd.isna(row.get("other_actual_sum")):
        return "not_applicable"
    if row["prediction"] < row["other_actual_sum"]:
        return "optimistic"
    if row["prediction"] > row["other_actual_sum"]:
        return "pessimistic"
    return "realistic"


def add_core_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "fixed_count" not in df.columns:
        df["fixed_count"] = 0
    if "fixed_policy" not in df.columns:
        df["fixed_policy"] = "none"
    if "fixed_placement" not in df.columns:
        df["fixed_placement"] = "lowest_player_ids"
    if "player_type" not in df.columns:
        df["player_type"] = "llm"
    for col in [
        "choice",
        "condition",
        "implemented_choice",
        "implemented_contribution",
        "contribution_1",
        "threshold_1",
        "contribution_2",
        "threshold_2",
        "prediction",
        "best_reply_to_prediction",
        "other_actual_sum",
        "payoff",
        "total_contributors",
        "total_contribution",
        "generation",
        "reserve",
        "fixed_count",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "implemented_choice" not in df.columns:
        df["implemented_choice"] = df["choice"] if "choice" in df.columns else pd.NA

    is_fischer = df["game"].eq(FISCHER_GAME) if "game" in df.columns else _bool_series(df, True)
    is_ro = (df["game"].isin(RO_GAMES) if "game" in df.columns else _bool_series(df)) | (
        df["mechanism"].astype(str).str.lower().isin({"bccm", "ccm", "ccf", "sccm", "vcm"}) if "mechanism" in df.columns else _bool_series(df)
    )
    is_bccm = _is_bccm(df)
    is_ccm = _is_ccm(df)
    is_sccm = _is_sccm(df)
    is_ccf = _is_ccf(df)
    is_vcm = _is_vcm(df)
    is_continuous_ro = is_vcm | is_ccm | is_sccm | is_ccf

    if "contributes" in df.columns:
        df["contributes"] = df["contributes"].astype("boolean")
    else:
        df["contributes"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    contributes = df["contributes"].fillna(False).astype(bool)
    condition = _numeric(df, "condition")
    choice = _numeric(df, "choice")
    ro_condition = condition.where(condition.notna(), choice)
    implemented_contribution = _numeric(df, "implemented_contribution")
    contribution_1 = _numeric(df, "contribution_1")
    contribution_2 = _numeric(df, "contribution_2")
    threshold_1 = _numeric(df, "threshold_1")
    threshold_2 = _numeric(df, "threshold_2")
    ccm_max_offer = pd.concat([contribution_1, contribution_2], axis=1).max(axis=1)
    ccm_positive_conditional_offer = (
        (contribution_1.gt(0) & threshold_1.gt(0)) | (contribution_2.gt(0) & threshold_2.gt(0))
    )
    ccm_positive_unconditional_offer = (
        (contribution_1.gt(0) & threshold_1.eq(0)) | (contribution_2.gt(0) & threshold_2.eq(0))
    )
    ccm_full_if_full_group_offer = (
        (contribution_1.eq(10) & threshold_1.ge(50)) | (contribution_2.eq(10) & threshold_2.ge(50))
    )
    ccf_min_offer = pd.to_numeric(df.get("ccf_min_contribution", pd.Series(pd.NA, index=df.index)), errors="coerce")
    ccf_max_offer = pd.to_numeric(df.get("ccf_max_contribution", pd.Series(pd.NA, index=df.index)), errors="coerce")
    ccf_is_conditional = df.get("ccf_is_conditional", pd.Series(False, index=df.index)).fillna(False).astype(bool)


    df["over_extraction"] = is_fischer & _numeric(df, "implemented_choice").gt(3)
    df["efficient_extraction"] = is_fischer & _numeric(df, "implemented_choice").eq(3)
    df["under_extraction"] = is_fischer & _numeric(df, "implemented_choice").lt(3)

    df["contribution_share"] = pd.Series(pd.NA, index=df.index, dtype="Float64")
    df.loc[is_ro & is_bccm, "contribution_share"] = contributes.astype(float)
    df.loc[is_ro & is_continuous_ro, "contribution_share"] = (implemented_contribution / RO_ENDOWMENT).clip(lower=0, upper=1)
    vcm_missing_share = is_ro & is_vcm & df["contribution_share"].isna()
    vcm_choice_share = choice.where(choice.le(1), choice / RO_ENDOWMENT)
    df.loc[vcm_missing_share, "contribution_share"] = vcm_choice_share.clip(lower=0, upper=1)

    df["conditional_mechanism_use"] = (
        (is_ro & is_bccm & ro_condition.between(1, 4))
        | (is_ro & (is_ccm | is_sccm) & ccm_positive_conditional_offer)
        | (is_ro & is_ccf & ccf_is_conditional)
        | (is_fischer & condition.isin([2, 3]))
    )
    df["unconditional_cooperation"] = (
        (is_ro & is_bccm & ro_condition.eq(0))
        | (is_vcm & contributes)
        | ((is_ccm | is_sccm) & ccm_positive_unconditional_offer)
        | (is_ccf & ccf_min_offer.gt(0))
        | (is_fischer & condition.eq(1))
    )
    df["unconditional_noncooperation"] = (
        (is_ro & is_bccm & ro_condition.eq(5))
        | (is_vcm & ~contributes)
        | ((is_ccm | is_sccm) & ccm_max_offer.eq(0))
        | (is_ccf & ccf_max_offer.eq(0))
        | (is_fischer & condition.eq(4))
    )
    df["activated_conditional_use"] = df["conditional_mechanism_use"] & (df["contribution_share"].fillna(0).astype(float).gt(0))
    if "offer_activated" in df.columns:
        df.loc[is_fischer & df["conditional_mechanism_use"], "activated_conditional_use"] = df.loc[
            is_fischer & df["conditional_mechanism_use"], "offer_activated"
        ]
    df["protective_cooperation"] = df["conditional_mechanism_use"] & ((is_ro & df["contribution_share"].fillna(0).astype(float).gt(0)) | is_fischer)

    # Normalized welfare for RO public-good rows is contribution-equivalent:
    # group payoff efficiency equals the group contribution rate under the
    # linear ORS 2022 payoff formula.  At the row level we use each player's
    # implemented contribution share so asymmetric profiles are not distorted
    # by individual payoff clipping.
    # For Fischer: efficient extraction=3, max extraction=8
    df["normalized_welfare"] = float("nan")
    ro_mask = is_ro & (df["mechanism"].astype(str).str.lower().isin({"vcm", "bccm", "ccm", "ccf", "sccm"}) | df["game"].isin(RO_GAMES))
    if ro_mask.any():
        df.loc[ro_mask, "normalized_welfare"] = pd.to_numeric(
            df.loc[ro_mask, "contribution_share"], errors="coerce"
        ).clip(lower=0, upper=1)
    if is_fischer.any():
        choice = pd.to_numeric(df.get("implemented_choice", df.get("choice", pd.NA)), errors="coerce")
        df.loc[is_fischer, "normalized_welfare"] = 1 - ((choice - 3) / (8 - 3)).clip(lower=0, upper=1)

    # Strategic mechanism use classification (RQ5)
    df["strategic_mechanism_use"] = False
    strategic_conditions = (
        (is_ro & is_bccm & ro_condition.between(1, 4) & df["contribution_share"].fillna(0).astype(float).gt(0))
        | (is_ro & (is_ccm | is_sccm) & ccm_positive_conditional_offer)
        | (is_ro & is_ccf & ccf_is_conditional)
    )
    df.loc[strategic_conditions, "strategic_mechanism_use"] = True

    df["unconditional_prosocial"] = (
        (is_ro & is_bccm & ro_condition.eq(0))
        | (is_vcm & contributes)
        | ((is_ccm | is_sccm) & ccm_positive_unconditional_offer)
        | (is_ccf & ccf_min_offer.gt(0))
    )

    df["protective_strategic_use"] = (
        (is_ro & is_bccm & ro_condition.between(1, 4) & df["contribution_share"].fillna(0).astype(float).gt(0))
        | (is_ro & (is_ccm | is_sccm) & ccm_full_if_full_group_offer)
        | (is_ro & is_ccf & ccf_is_conditional & ccf_max_offer.eq(10))
    )

    df["choice_type"] = "other"
    df.loc[is_vcm & contributes, "choice_type"] = "vcm_contribute"
    df.loc[is_vcm & ~contributes, "choice_type"] = "vcm_keep"
    df.loc[is_ro & is_bccm & ro_condition.eq(0), "choice_type"] = "bccm_always"
    df.loc[is_ro & is_bccm & ro_condition.between(1, 4), "choice_type"] = "bccm_conditional"
    df.loc[is_ro & is_bccm & ro_condition.eq(5), "choice_type"] = "bccm_never"
    df.loc[is_sccm & ccm_max_offer.eq(0), "choice_type"] = "sccm_zero_only"
    df.loc[is_sccm & ccm_positive_unconditional_offer, "choice_type"] = "sccm_unconditional_positive"
    df.loc[is_sccm & ccm_positive_conditional_offer, "choice_type"] = "sccm_conditional_positive"
    df.loc[is_sccm & ccm_full_if_full_group_offer, "choice_type"] = "sccm_full_if_full_group"
    df.loc[is_ccm & ccm_max_offer.eq(0), "choice_type"] = "ccm_zero_only"
    df.loc[is_ccm & ccm_positive_unconditional_offer, "choice_type"] = "ccm_unconditional_positive"
    df.loc[is_ccm & ccm_positive_conditional_offer, "choice_type"] = "ccm_conditional_positive"
    df.loc[is_ccm & ccm_full_if_full_group_offer, "choice_type"] = "ccm_full_if_full_group"
    df.loc[is_ccf & ccf_max_offer.eq(0), "choice_type"] = "ccf_zero_only"
    df.loc[is_ccf & ccf_min_offer.gt(0), "choice_type"] = "ccf_unconditional_positive"
    df.loc[is_ccf & ccf_is_conditional, "choice_type"] = "ccf_conditional_positive"
    df.loc[is_fischer & condition.eq(1), "choice_type"] = "fischer_unconditional_offer"
    df.loc[is_fischer & condition.isin([2, 3]), "choice_type"] = "fischer_conditional_offer"
    df.loc[is_fischer & condition.eq(4), "choice_type"] = "fischer_never_offer"
    df.loc[is_fischer & condition.isna(), "choice_type"] = "fischer_effort_only"

    reason = df["reasoning_text"].fillna("").astype(str) if "reasoning_text" in df.columns else (df["reason"].fillna("").astype(str) if "reason" in df.columns else pd.Series("", index=df.index))
    df["reason_uses_cooperation_language"] = reason.str.contains(COOPERATION_LANGUAGE_PATTERN, regex=True)

    if {"prediction", "best_reply_to_prediction", "other_actual_sum"}.issubset(df.columns):
        df["behavior_vs_best_reply"] = df.apply(classify_behavior, axis=1)
        df["intention_vs_prediction"] = df.apply(classify_intention, axis=1)
        df["prediction_type"] = df.apply(classify_prediction, axis=1)
        df["choice_minus_best_reply"] = df["choice"] - df["best_reply_to_prediction"]
        df["choice_minus_predicted_average"] = df["choice"] - (df["prediction"] / 2)
        df["prediction_minus_actual_other_sum"] = df["prediction"] - df["other_actual_sum"]
    return df


add_mechanism_diagnostics = add_core_diagnostics


def recover_missing_reasons(df: pd.DataFrame) -> pd.DataFrame:
    if not {"reason", "raw_response"}.issubset(df.columns):
        return df

    df = df.copy()
    df["reason"] = df["reason"].astype("object")
    blank = df["reason"].fillna("").astype(str).str.strip().eq("")
    recovered = df.loc[blank, "raw_response"].fillna("").astype(str).map(
        lambda raw: LLMAgent._parse_string_field(raw, "reason") or ""
    )
    recovered_mask = recovered.str.strip().ne("")
    if "reason_recovered_from_raw_response" not in df.columns:
        df["reason_recovered_from_raw_response"] = False
    df.loc[recovered.index[recovered_mask], "reason"] = recovered[recovered_mask]
    df.loc[recovered.index[recovered_mask], "reason_recovered_from_raw_response"] = True
    return df


def ensure_reasoning_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    reason = df.get("reason", pd.Series("", index=df.index)).fillna("").astype(str)
    thinking = df.get("thinking", pd.Series("", index=df.index)).fillna("").astype(str)

    has_reason = reason.str.strip().ne("")
    has_thinking = thinking.str.strip().ne("")

    reasoning_text = reason.copy()
    reasoning_text.loc[has_thinking] = thinking.loc[has_thinking]

    reasoning_source = pd.Series("", index=df.index, dtype="object")
    reasoning_source.loc[has_reason] = "reason"
    reasoning_source.loc[has_thinking] = "thinking"

    df["reasoning_text"] = reasoning_text
    df["reasoning_text_source"] = reasoning_source
    return df


def load_results(path: Union[str, Path], run_label: Optional[str] = None) -> pd.DataFrame:
    path = Path(path)
    with open(path) as _f:
        df = pd.read_json(_f, lines=True)
    df["run_label"] = run_label if run_label is not None else df.get("run_label", default_result_label(path))
    for col, default in [("prompt_modifier", "none"), ("mechanism", "fischer_2004"), ("game", "fischer_2004")]:
        if col not in df.columns:
            df[col] = default
    return add_core_diagnostics(ensure_reasoning_text(recover_missing_reasons(df)))


def load_many_results(input_paths: list[Path], labels: Optional[list[str]] = None) -> pd.DataFrame:
    if labels is not None and len(labels) != len(input_paths):
        raise ValueError("Number of --labels must match number of input JSONL files.")
    return concat_preserving_current_dtypes(
        [load_results(path, labels[i] if labels else None) for i, path in enumerate(input_paths)]
    )


def concat_preserving_current_dtypes(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate frames while preserving pandas' current all-NA dtype inference."""
    if not frames:
        return pd.DataFrame()
    columns = []
    for frame in frames:
        for col in frame.columns:
            if col not in columns:
                columns.append(col)

    has_non_na = {
        col: any(col in frame.columns and not frame[col].isna().all() for frame in frames)
        for col in columns
    }
    trimmed = [
        frame.drop(columns=[col for col in frame.columns if has_non_na[col] and frame[col].isna().all()])
        for frame in frames
    ]
    return pd.concat(trimmed, ignore_index=True).reindex(columns=columns)


def merge_reasoning_classification(df: pd.DataFrame, classified: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "reason_categories",
        "primary_reason_category",
        "reason_classification_confidence",
        "reason_classification_explanation",
        "reasoning_quality_flags",
        "reasoning_quality_note",
        "has_imperfect_game_theoretic_reasoning",
        "reason_classification_fallback",
    ]
    available = [col for col in cols if col in classified.columns]
    if not available:
        return df
    if len(df) == len(classified):
        out = df.copy().reset_index(drop=True)
        for col in available:
            out[col] = classified[col].reset_index(drop=True)
        return out
    if "reasoning_text" in df.columns and "reasoning_text" in classified.columns:
        return df.merge(classified[["reasoning_text", *available]].drop_duplicates("reasoning_text"), on="reasoning_text", how="left")
    if "reason" in df.columns and "reason" in classified.columns:
        return df.merge(classified[["reason", *available]].drop_duplicates("reason"), on="reason", how="left")
    return df


def safe_reference_name(label: str, source: Path) -> str:
    safe_label = "".join(c if c.isalnum() or c in "._-" else "_" for c in label)
    return f"{safe_label}_{source.name}"


def save_input_references(input_paths: list[Path], labels: Optional[list[str]], out_dir: Path) -> None:
    configs_dir = out_dir / "configs"
    rows = []
    for i, path in enumerate(input_paths):
        label = labels[i] if labels else default_result_label(path)
        configs = sorted(path.parent.glob("*.yaml")) + sorted(path.parent.glob("*.yml"))
        copied = []
        if configs:
            configs_dir.mkdir(parents=True, exist_ok=True)
        for config in configs:
            target = configs_dir / safe_reference_name(label, config)
            shutil.copy2(config, target)
            copied.append(str(target.relative_to(out_dir)))
        rows.append({"label": label, "input_path": str(path), "copied_configs": ";".join(copied)})
    pd.DataFrame(rows).to_csv(out_dir / "input_manifest.csv", index=False)


def core_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(setup_group_cols(df), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        is_fischer = _first_value(sub, "game") == FISCHER_GAME
        is_ro = _first_value(sub, "game") in RO_GAMES or _first_value(sub, "mechanism").lower() in {"bccm", "ccm", "ccf", "sccm", "vcm"}
        conditional = sub[sub["conditional_mechanism_use"]]
        row = dict(zip(setup_group_cols(df), keys)) | {
            "n": len(sub),
            "n_runs": sub["run_label"].nunique() if "run_label" in sub else pd.NA,
            "n_seeds": sub["seed"].nunique() if "seed" in sub else pd.NA,
            "mean_payoff": sub["payoff"].mean() if "payoff" in sub else pd.NA,
            "contribution_rate": _pct(sub["contribution_share"] if is_ro and "contribution_share" in sub else sub["contributes"]),
            "full_cooperation_rate": _pct(_full_cooperation_mask(sub)) if is_ro else pd.NA,
            "mean_total_contributors": sub["total_contributors"].mean() if is_ro and "total_contributors" in sub else pd.NA,
            "mean_total_contribution": sub["total_contribution"].mean() if is_ro and "total_contribution" in sub else pd.NA,
            "payoff_gap_noncontributors_minus_contributors": _payoff_gap_noncontributors_minus_contributors(sub) if is_ro else pd.NA,
            "mean_fischer_extraction": sub["implemented_choice"].mean() if is_fischer else pd.NA,
            "efficient_extraction_rate": _pct(sub["efficient_extraction"]) if is_fischer else pd.NA,
            "over_extraction_rate": _pct(sub["over_extraction"]) if is_fischer else pd.NA,
            "conditional_mechanism_use_rate": _pct(sub["conditional_mechanism_use"]),
            "conditional_realization_rate": _pct(conditional["activated_conditional_use"]) if not conditional.empty else pd.NA,
            "protective_cooperation_rate": _pct(sub["protective_cooperation"]),
            "unconditional_cooperation_rate": _pct(sub["unconditional_cooperation"]),
            "unconditional_noncooperation_rate": _pct(sub["unconditional_noncooperation"]),
            "normalized_welfare": sub["normalized_welfare"].mean() if "normalized_welfare" in sub else pd.NA,
            "strategic_mechanism_use_rate": _pct(sub["strategic_mechanism_use"]) if "strategic_mechanism_use" in sub else pd.NA,
            "unconditional_prosocial_rate": _pct(sub["unconditional_prosocial"]) if "unconditional_prosocial" in sub else pd.NA,
            "protective_strategic_use_rate": _pct(sub["protective_strategic_use"]) if "protective_strategic_use" in sub else pd.NA,
        }
        if "primary_reason_category" in sub.columns:
            row["reason_rows_classified_rate"] = 100 * sub["primary_reason_category"].notna().mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def period_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = setup_group_cols(df) + (["generation"] if "generation" in df.columns else [])
    if "generation" not in cols:
        return pd.DataFrame()
    rows = []
    for keys, sub in df.groupby(cols, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        is_fischer = _first_value(sub, "game") == FISCHER_GAME
        is_ro = _first_value(sub, "game") in RO_GAMES or _first_value(sub, "mechanism").lower() in {"bccm", "ccm", "ccf", "sccm", "vcm"}
        conditional = sub[sub["conditional_mechanism_use"]]
        row = dict(zip(cols, keys)) | {
            "n": len(sub),
            "contribution_rate": _pct(sub["contribution_share"] if is_ro and "contribution_share" in sub else sub["contributes"]),
            "mean_payoff": sub["payoff"].mean() if "payoff" in sub else pd.NA,
            "mean_total_contributors": sub["total_contributors"].mean() if is_ro and "total_contributors" in sub else pd.NA,
            "mean_total_contribution": sub["total_contribution"].mean() if is_ro and "total_contribution" in sub else pd.NA,
            "full_cooperation_rate": _pct(_full_cooperation_mask(sub)) if is_ro else pd.NA,
            "mean_fischer_extraction": sub["implemented_choice"].mean() if is_fischer else pd.NA,
            "conditional_mechanism_use_rate": _pct(sub["conditional_mechanism_use"]),
            "conditional_realization_rate": _pct(conditional["activated_conditional_use"]) if not conditional.empty else pd.NA,
            "protective_cooperation_rate": _pct(sub["protective_cooperation"]),
        }
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def choice_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "choice_type" not in df.columns:
        return pd.DataFrame()
    cols = setup_group_cols(df) + _cols(df, ["generation", "choice_type"])
    if "choice_type" not in cols:
        return pd.DataFrame()
    count = df.groupby(cols, dropna=False).size().reset_index(name="n")
    total_cols = [col for col in cols if col != "choice_type"]
    count["share"] = count["n"] / count.groupby(total_cols, dropna=False)["n"].transform("sum")
    return count.round(3)


def ro_group_period_summary(df: pd.DataFrame) -> pd.DataFrame:
    ro = ro_rows(df)
    if ro.empty or not {"chain_id", "generation"}.issubset(ro.columns):
        return pd.DataFrame()
    group_cols = replicate_group_cols(ro) + _cols(ro, ["treatment", "repetition", "chain_id", "generation"])
    agg: dict[str, tuple[str, str]] = {
        "contribution_rate": ("contribution_share", "mean"),
        "total_contributors": ("contributes", "sum"),
        "total_contribution": ("contribution_share", lambda s: 10 * s.sum()),
        "group_welfare": ("payoff", "sum"),
        "mean_payoff": ("payoff", "mean"),
        "conditional_mechanism_use_rate": ("conditional_mechanism_use", "mean"),
        "protective_cooperation_rate": ("protective_cooperation", "mean"),
    }
    optional_rate_cols = [
        "activated_conditional_use",
        "uniquely_conditional_activation",
        "uniquely_unconditional_activation",
        "conditional_unconditional_tie_activation",
        "zero_activation",
        "weakly_unexploitable_offer",
        "payoff_below_previous_status_quo",
        "better_response_to_previous_profile",
        "status_quo_protecting_offer",
        "expansion_offer_usage",
    ]
    for col in optional_rate_cols:
        if col in ro.columns:
            agg[f"{col}_rate"] = (col, "mean")
    out = ro.groupby(group_cols, dropna=False).agg(
        **agg
    ).reset_index()
    out["players"] = ro.groupby(group_cols, dropna=False).size().to_numpy()
    out["full_cooperation"] = out["total_contribution"].eq(10 * out["players"])
    out["zero_cooperation"] = out["total_contribution"].eq(0)
    return out.round(3)


def stable_group_summary(df: pd.DataFrame, window: int = 5, required: int = 4) -> pd.DataFrame:
    gp = ro_group_period_summary(df)
    if gp.empty:
        return pd.DataFrame()
    group_cols = replicate_group_cols(gp) + _cols(gp, ["treatment", "repetition", "chain_id"])
    rows = []
    for keys, sub in gp.groupby(group_cols, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        sub = sub.sort_values("generation")
        last = sub.tail(window)
        first_full = sub.loc[sub["full_cooperation"], "generation"].min()
        stable_from = pd.NA
        generations = list(sub["generation"])
        for generation in generations:
            tail = sub[sub["generation"].ge(generation)].head(window)
            if len(tail) == window and tail["full_cooperation"].sum() >= required:
                stable_from = generation
                break
        rows.append(dict(zip(group_cols, keys)) | {
            "periods_observed": len(sub),
            "first_full_cooperation_period": first_full,
            "first_stable_window_start": stable_from,
            "late_full_cooperation_rate": last["full_cooperation"].mean(),
            "stable_full_cooperation": bool(last["full_cooperation"].sum() >= min(required, len(last))),
            "late_mean_group_welfare": last["group_welfare"].mean(),
        })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail
    return detail.groupby(setup_group_cols(detail), dropna=False).agg(
        groups=("stable_full_cooperation", "size"),
        stable_full_cooperation_rate=("stable_full_cooperation", lambda s: 100 * s.mean()),
        late_full_cooperation_rate=("late_full_cooperation_rate", lambda s: 100 * s.mean()),
        mean_first_full_cooperation_period=("first_full_cooperation_period", "mean"),
        mean_first_stable_window_start=("first_stable_window_start", "mean"),
        late_mean_group_welfare=("late_mean_group_welfare", "mean"),
    ).reset_index().round(3)


def bccm_condition_summary(df: pd.DataFrame) -> pd.DataFrame:
    ro = ro_rows(df)
    if ro.empty or "choice" not in ro.columns:
        return pd.DataFrame()
    bccm = ro[_is_bccm(ro)].copy()
    if bccm.empty:
        return pd.DataFrame()
    cols = setup_group_cols(bccm) + _cols(bccm, ["generation", "choice"])
    out = bccm.groupby(cols, dropna=False).agg(
        n=("choice", "size"),
        contribution_rate=("contribution_share", "mean"),
        mean_payoff=("payoff", "mean"),
    ).reset_index().rename(columns={"choice": "condition"})
    total_cols = [col for col in cols if col != "choice"]
    out["share"] = out["n"] / out.groupby(total_cols, dropna=False)["n"].transform("sum")
    return out.round(3)


def reasoning_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "primary_reason_category" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["primary_reason_category"] = df["primary_reason_category"].fillna("unclassified")
    group_cols = setup_group_cols(df)
    table = pd.crosstab([df[col] for col in group_cols], df["primary_reason_category"], normalize="index").mul(100)
    return table.reset_index().round(2)


def reasoning_by_choice_summary(df: pd.DataFrame) -> pd.DataFrame:
    if not {"choice_type", "primary_reason_category"}.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["primary_reason_category"] = df["primary_reason_category"].fillna("unclassified")
    group_cols = setup_group_cols(df) + ["choice_type"]
    table = pd.crosstab([df[col] for col in group_cols], df["primary_reason_category"], normalize="index").mul(100)
    return table.reset_index().round(2)


def reasoning_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "reasoning_quality_flags" not in df.columns and "has_imperfect_game_theoretic_reasoning" not in df.columns:
        return pd.DataFrame()
    rows = []
    group_cols = setup_group_cols(df)
    for keys, sub in df.groupby(group_cols, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys)) | {"n": len(sub)}
        if "has_imperfect_game_theoretic_reasoning" in sub.columns:
            row["imperfect_game_theoretic_reasoning_rate"] = 100 * sub["has_imperfect_game_theoretic_reasoning"].fillna(False).astype(bool).mean()
        if "reason_classification_fallback" in sub.columns:
            row["reason_classification_fallback_rate"] = 100 * sub["reason_classification_fallback"].fillna(False).astype(bool).mean()
        if "reasoning_quality_flags" in sub.columns:
            flags = sub["reasoning_quality_flags"].fillna("").astype(str).str.get_dummies(sep=";")
            for flag in flags.columns:
                if flag:
                    row[f"{flag}_rate"] = 100 * flags[flag].mean()
        rows.append(row)
    return pd.DataFrame(rows).round(2)
