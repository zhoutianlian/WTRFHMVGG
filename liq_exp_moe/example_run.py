from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Union

import numpy as np
import pandas as pd

from backtest import (
    BacktestConfig,
    load_artifacts,
    predict_with_artifacts,
    run_walk_forward,
    run_walk_forward_time_window,
    train_and_save,
)
from log_config import setup_logging

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parent

DEFAULT_CONFIG_PATH = Path("liq_exp_moe/configs/run.json")
DEFAULT_TASK = "append_new_predictions"

DEFAULT_INPUT_PATH = "liq_pressure_hmm/output/hmm_state.csv"
DEFAULT_LOG_DIR = "liq_exp_moe/logs"
DEFAULT_PRED_PATH = "liq_exp_moe/predictions/moe_exp.csv"
DEFAULT_PRED_SUBSET_PATH = "liq_exp_moe/predictions/moe_exp_subset.csv"
DEFAULT_MODEL_PATH = "liq_exp_moe/trained_model/model.joblib"


def _resolve_repo_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _resolve_input_path(path: Union[str, Path]) -> Path:
    """
    Resolve an input path relative to the repo root, with a fallback to the module dir
    for backward compatibility (e.g. legacy `input/hmm_state.csv` under `liq_exp_moe/`).
    """
    p = Path(path)
    if p.is_absolute():
        return p
    repo_candidate = (REPO_ROOT / p).resolve()
    if repo_candidate.exists():
        return repo_candidate
    legacy_candidate = (MODULE_DIR / p).resolve()
    if legacy_candidate.exists():
        logging.warning(
            "Input path %s not found under repo root; using %s for backward compatibility.",
            path,
            legacy_candidate,
        )
        return legacy_candidate
    return repo_candidate


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _default_execution_config() -> dict[str, Any]:
    return {
        "task": DEFAULT_TASK,
        "input_path": DEFAULT_INPUT_PATH,
        "existing_pred_path": DEFAULT_PRED_PATH,
        "output_path": DEFAULT_PRED_PATH,
        "subset_output_path": DEFAULT_PRED_SUBSET_PATH,
        "model_path": DEFAULT_MODEL_PATH,
        "log_dir": DEFAULT_LOG_DIR,
        "backtest_config": {},
    }


def _merge_execution_config(base: MutableMapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update({k: v for k, v in updates.items() if k != "backtest_config"})
    merged["backtest_config"] = {
        **dict(base.get("backtest_config", {}) or {}),
        **dict(updates.get("backtest_config", {}) or {}),
    }
    return merged


def _apply_overrides(obj: Any, overrides: Mapping[str, Any], *, label: str) -> None:
    for key, value in overrides.items():
        if hasattr(obj, key):
            setattr(obj, key, value)
        else:
            logging.warning("Ignoring unknown %s field: %s", label, key)


def build_backtest_config(overrides: Optional[Mapping[str, Any]] = None) -> BacktestConfig:
    cfg = BacktestConfig()
    if not overrides:
        return cfg

    nested = {
        "gate_config": cfg.gate_config,
        "hazard_config": cfg.hazard_config,
        "price_config": cfg.price_config,
        "conformal_config": cfg.conformal_config,
        "age_bucket_config": cfg.age_bucket_config,
    }
    for key, value in overrides.items():
        if key in nested and isinstance(value, dict):
            _apply_overrides(nested[key], value, label=key)
            continue
        if hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            logging.warning("Ignoring unknown BacktestConfig field: %s", key)
    return cfg


def make_synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time_index = pd.date_range(start=datetime(2023, 1, 1), periods=n, freq="10T")
    drift = 0.0002
    vol = 0.01
    returns = rng.normal(drift, vol, size=n)
    logp = returns.cumsum()
    price = np.exp(logp)
    hmm_state = rng.integers(1, 6, size=n)
    P_eff_L = np.abs(rng.normal(10, 5, size=n))
    P_eff_S = np.abs(rng.normal(10, 5, size=n))
    df = pd.DataFrame(
        {"time": time_index, "price": price, "hmm_state": hmm_state, "P_eff_L": P_eff_L, "P_eff_S": P_eff_S}
    )
    return df


def train_pred(
    input_path: str = DEFAULT_INPUT_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    config: Optional[BacktestConfig] = None,
    log_dir: str = DEFAULT_LOG_DIR,
) -> pd.DataFrame:
    setup_logging(log_dir=str(_resolve_repo_path(log_dir)))
    df = load_input(path=input_path)

    cfg = config or BacktestConfig(refit_every=144)
    model_file = _resolve_repo_path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    train_and_save(df, path=str(model_file), config=cfg)

    artifacts = load_artifacts(str(model_file))
    preds, _artifacts = predict_with_artifacts(df, artifacts)
    print(preds[["time", "mu_mix", "lo_95", "hi_95"]].tail())
    return preds


def load_input(path: str = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    input_file = _resolve_input_path(path)
    df = pd.read_csv(input_file)
    df = df.dropna(subset=["hmm_state"])
    df["time"] = pd.to_datetime(df["time"])
    print(f"Loaded {input_file} with shape {df.shape}")
    return df


def run_walk_forward_to_files(
    input_path: str = DEFAULT_INPUT_PATH,
    output_path: str = DEFAULT_PRED_PATH,
    subset_output_path: str = DEFAULT_PRED_SUBSET_PATH,
    config: Optional[BacktestConfig] = None,
    log_dir: str = DEFAULT_LOG_DIR,
) -> pd.DataFrame:
    setup_logging(log_dir=str(_resolve_repo_path(log_dir)))
    df = load_input(path=input_path)
    cfg = config or BacktestConfig()

    result = run_walk_forward(df, cfg)
    print(result[["time", "mu_mix", "lo_95", "hi_95"]].tail())

    out_file = _resolve_repo_path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_file, index=False)

    subset_file = _resolve_repo_path(subset_output_path)
    subset_file.parent.mkdir(parents=True, exist_ok=True)
    result[["time", "price", "hmm_state", "mu_mix"]].to_csv(subset_file, index=False)
    return result


def main() -> None:
    run_walk_forward_to_files()


def load_pred(path: str = DEFAULT_PRED_PATH) -> pd.DataFrame:
    pred_file = _resolve_repo_path(path)
    df = pd.read_csv(pred_file)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["time"] = pd.to_datetime(df["time"])
    print(f"Loaded {pred_file} with shape {df.shape}")
    return df


def append_new_predictions(
    input_path: str = DEFAULT_INPUT_PATH,
    existing_pred_path: str = DEFAULT_PRED_PATH,
    output_path: str = DEFAULT_PRED_PATH,
    subset_output_path: str = DEFAULT_PRED_SUBSET_PATH,
    config: Optional[BacktestConfig] = None,
    log_dir: str = DEFAULT_LOG_DIR,
) -> pd.DataFrame:
    """
    Run walk-forward predictions only for rows newer than the last timestamp in existing_pred_path,
    then append them to the historical predictions.
    """
    setup_logging(log_dir=str(_resolve_repo_path(log_dir)))

    existing_file = _resolve_repo_path(existing_pred_path)
    if not existing_file.exists():
        logging.info("Existing predictions not found at %s; running full walk-forward to initialize.", existing_file)
        return run_walk_forward_to_files(
            input_path=input_path,
            output_path=output_path,
            subset_output_path=subset_output_path,
            config=config,
            log_dir=log_dir,
        )

    df = load_input(path=input_path)
    hist_pred = load_pred(path=str(existing_file))

    last_pred_time = hist_pred["time"].max()
    new_rows_mask = df["time"] > last_pred_time
    if not new_rows_mask.any():
        print(f"No new rows beyond {last_pred_time}; nothing to append.")
        return hist_pred

    start_time = df.loc[new_rows_mask, "time"].min()
    end_time = df["time"].max()
    cfg = config or BacktestConfig()
    refit_every_hours = max(cfg.refit_every, 1) * cfg.bar_minutes / 60

    new_pred = run_walk_forward_time_window(
        df,
        prediction_start=start_time,
        prediction_end=end_time,
        refit_every_hours=refit_every_hours,
        config=cfg,
    )

    combined = (
        pd.concat([hist_pred, new_pred], ignore_index=True)
        .sort_values("time")
        .drop_duplicates(subset=["time"], keep="last")
        .reset_index(drop=True)
    )

    out_file = _resolve_repo_path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_file, index=False)

    subset_file = _resolve_repo_path(subset_output_path)
    subset_file.parent.mkdir(parents=True, exist_ok=True)
    combined[["time", "price", "hmm_state", "mu_mix"]].to_csv(subset_file, index=False)

    print(
        f"Appended {len(new_pred)} new predictions from {start_time} to {end_time}. "
        f"Combined predictions saved to {out_file} and subset to {subset_file}"
    )
    return combined


def evaluate() -> None:
    from evaluation import evaluate_predictions

    result_df = load_pred()
    res = evaluate_predictions(result_df, segment_cols=["hmm_state", "situation", "age_bucket", "intensity_decile"])
    print(res.overall)
    print(res.segments.get("hmm_state"))
    print(res.coverage)

    from backtest import BacktestConfig, run_walk_forward_time_window

    # cfg = BacktestConfig(train_days=365*4)  # or raise to use more history
    # result_df = run_walk_forward_time_window(
    #     df, prediction_start="2024-01-01", prediction_end="2024-02-01",
    #     refit_every_hours=144, config=cfg
    # )


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="liq_exp_moe runner (repo-root friendly)")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Config JSON path (repo-root relative or absolute).",
    )
    parser.add_argument(
        "--task",
        choices=["append_new_predictions", "walk_forward", "train_pred"],
        default=None,
        help="Override task in config.",
    )
    parser.add_argument("--input-path", default=None, help="Override input_path in config.")
    parser.add_argument("--existing-pred-path", default=None, help="Override existing_pred_path in config.")
    parser.add_argument("--output-path", default=None, help="Override output_path in config.")
    parser.add_argument("--subset-output-path", default=None, help="Override subset_output_path in config.")
    parser.add_argument("--log-dir", default=None, help="Override log_dir in config.")
    parser.add_argument("--print-config", action="store_true", help="Print effective config and exit.")
    return parser.parse_args(argv)


def run_cli(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)

    cfg = _default_execution_config()
    cfg_path = _resolve_repo_path(args.config)
    if cfg_path.exists():
        cfg = _merge_execution_config(cfg, _load_json(cfg_path))
    else:
        print(f"[liq_exp_moe] Config not found at {cfg_path}; using defaults.")

    if args.task is not None:
        cfg["task"] = args.task
    if args.input_path is not None:
        cfg["input_path"] = args.input_path
    if args.existing_pred_path is not None:
        cfg["existing_pred_path"] = args.existing_pred_path
    if args.output_path is not None:
        cfg["output_path"] = args.output_path
    if args.subset_output_path is not None:
        cfg["subset_output_path"] = args.subset_output_path
    if args.log_dir is not None:
        cfg["log_dir"] = args.log_dir

    setup_logging(log_dir=str(_resolve_repo_path(cfg["log_dir"])))

    effective_cfg = dict(cfg)
    effective_cfg["config_path"] = str(cfg_path)
    effective_cfg["resolved_paths"] = {
        "input_path": str(_resolve_input_path(cfg["input_path"])),
        "existing_pred_path": str(_resolve_repo_path(cfg["existing_pred_path"])),
        "output_path": str(_resolve_repo_path(cfg["output_path"])),
        "subset_output_path": str(_resolve_repo_path(cfg["subset_output_path"])),
        "model_path": str(_resolve_repo_path(cfg["model_path"])),
        "log_dir": str(_resolve_repo_path(cfg["log_dir"])),
    }

    if args.print_config:
        print(json.dumps(effective_cfg, indent=2, ensure_ascii=False))
        return

    bt_cfg = build_backtest_config(cfg.get("backtest_config"))
    task = str(cfg.get("task") or DEFAULT_TASK)
    if task == "append_new_predictions":
        append_new_predictions(
            input_path=cfg["input_path"],
            existing_pred_path=cfg["existing_pred_path"],
            output_path=cfg["output_path"],
            subset_output_path=cfg["subset_output_path"],
            config=bt_cfg,
            log_dir=cfg["log_dir"],
        )
        return
    if task == "walk_forward":
        run_walk_forward_to_files(
            input_path=cfg["input_path"],
            output_path=cfg["output_path"],
            subset_output_path=cfg["subset_output_path"],
            config=bt_cfg,
            log_dir=cfg["log_dir"],
        )
        return
    if task == "train_pred":
        train_pred(
            input_path=cfg["input_path"],
            model_path=cfg["model_path"],
            config=bt_cfg,
            log_dir=cfg["log_dir"],
        )
        return
    raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    run_cli()
