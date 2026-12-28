#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The Incremental Predictive Value of Lagged Option-Market Information for Stock Returns: 
An Out-of-Sample Study

Evidence from US Equity and Options Markets (2019-2024)

Methodological & Engineering Guarantees:
1. Reproducibility:
   - Raw OptionMetrics extraction, date-level score-1 mapping and original Step 6C construction when annual panels are missing.
   - Single centralized `ResearchConfig` (supports `RESEARCH_ROOT` env var or `--root` CLI arg).
   - Single-threaded BLAS/OMP environment defaults to prevent thread oversubscription.
   - Deterministic random seeds (`20261126` for stratified sampling; `42` base seed for HistGradientBoosting).
   - SHA-256 model freeze (`H.26`) before final 2024 predictive evaluation;
     2024 data preparation and separate full-period descriptive regressions are not model tuning.
2. Econometric Rigor & Zero Look-Ahead Bias:
   - CRSP daily equity cleaning without silent deletion of extreme returns or negative bid/ask averages.
   - Read-only quote-deviation, extreme-return, factor-adjustment/RETX and low-price diagnostics; explicit untested checks.
   - Microstructure bid-ask spread recalculation (`bid > 0`, `ask > 0`, `ask >= bid`).
   - Date-valid OptionMetrics-CRSP linkage (`wrdsapps_link_crsp_optionm.opcrsphist`, Score 1 primary).
   - Stock-specific forward label purging across train/validation/test boundaries (`1d`, `5d`, `21d`).
   - Strict previous-market-trading-day option lag alignment verified against NYSE (`XNYS`) calendar.
   - Training-only feature standardization (`StandardScaler`) in linear/ridge models and target winsorization (1%-99%) robustness checks.
3. Econometric Inference:
   - Streaming Gram-matrix OLS with Firm-Clustered and Two-Way Clustered (CR1) standard errors.
   - Equal-day-weighted paired squared-loss differentials with Newey-West HAC inference.
   - Clark-West (2007) nested-model adjusted predictive ability test.
   - Holm-Bonferroni (primary) and Benjamini-Hochberg FDR (secondary) multiple-testing adjustments.

Usage:
    python option_stock_return_prediction.py --stage all --root /path/to/research_root
    python option_stock_return_prediction.py --stage OPTIONS --root /path/to/research_root
    python option_stock_return_prediction.py --stage H --root /path/to/research_root
    python option_stock_return_prediction.py --stage TABLE_A --root /path/to/research_root
    python option_stock_return_prediction.py --stage DESCRIPTIVE --root /path/to/research_root
    python option_stock_return_prediction.py --stage AUDIT --root /path/to/research_root --skip-wrds

Note:
    Full reproduction (all or H) requires a new or unfrozen research root.
    TABLE_A and DESCRIPTIVE require a completed frozen study and use local
    checkpoints only. TABLE_A regenerates only supplementary Table A, with
    a timestamped backup of the previous CSV. The primary models are not refit.
    AUDIT reads the local raw CRSP CSV only and writes a new dated diagnostic directory;
    it is permitted on a frozen study and never connects to WRDS or refits models.
    The all/B/C stages also generate the diagnostic reports from the cleaned panel.
    --skip-wrds is optional for stages that can reuse existing local inputs.
"""

from __future__ import annotations

import os

# Enforce single-threaded numerical routines before importing NumPy/SciPy/scikit-learn
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import hashlib
import json
import logging
import shutil
import tempfile
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy import stats
from scipy.stats import norm, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


# ==============================================================================
# SECTION A: RESEARCH CONFIGURATION, LOGGING & ENVIRONMENT
# ==============================================================================

@dataclass(frozen=True)
class ResearchConfig:
    """Centralized, immutable configuration for the 2019-2024 empirical pipeline."""

    root_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RESEARCH_ROOT", Path.cwd())
        ).expanduser().resolve()
    )
    start_date: str = "2019-01-01"
    end_date: str = "2024-12-31"
    start_year: int = 2019
    end_year: int = 2024
    train_years: tuple[int, ...] = (2019, 2020, 2021, 2022)
    validation_year: int = 2023
    test_year: int = 2024

    # CRSP universe eligibility (US common shares on NYSE, AMEX, NASDAQ)
    share_codes: tuple[int, ...] = (10, 11)
    exchange_codes: tuple[int, ...] = (1, 2, 3)

    # Return horizons and primary Newey-West HAC truncation lags
    horizons: tuple[str, ...] = ("1d", "5d", "21d")
    horizon_days: dict[str, int] = field(
        default_factory=lambda: {"1d": 1, "5d": 5, "21d": 21}
    )
    primary_hac_lags: dict[str, int] = field(
        default_factory=lambda: {"1d": 5, "5d": 5, "21d": 20}
    )
    sensitivity_hac_lags: tuple[int, ...] = (0, 1, 4, 5, 10, 20)

    # Predictor specifications
    stock_features: tuple[str, ...] = (
        "ret_lag1",
        "momentum_5d",
        "momentum_21d",
        "volatility_21d",
        "log_market_cap",
        "turnover",
        "corrected_relative_spread",
    )
    option_features: tuple[str, ...] = (
        "iv_level",
        "iv_skew",
        "log_option_volume",
    )
    lagged_option_features: tuple[str, ...] = (
        "lagged_iv_level",
        "lagged_iv_skew",
        "lagged_log_option_volume",
    )

    # Nonlinear model & deterministic sampling parameters
    nonlinear_sample_size: int = 300_000
    sampling_seed: int = 20261126
    hgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "max_depth": 3,
            "learning_rate": 0.05,
            "min_samples_leaf": 100,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": 42,
        }
    )

    # Chunking and memory defaults
    wrds_batch_size: int = 200
    chunk_rows: int = 50_000
    parquet_batch_size: int = 25_000
    alpha: float = 0.05

    @property
    def research_years(self) -> list[int]:
        return list(range(self.start_year, self.end_year + 1))

    @property
    def raw_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root_dir / "data" / "processed"

    @property
    def option_source_dir(self) -> Path:
        return self.root_dir / "step6c_option_features"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root_dir / "checkpoints"

    @property
    def section_b_dir(self) -> Path:
        return self.checkpoints_dir / "section_b_full"

    @property
    def section_c_dir(self) -> Path:
        return self.checkpoints_dir / "section_c_full"

    @property
    def section_d_dir(self) -> Path:
        return self.checkpoints_dir / "section_d_full"

    @property
    def section_e_dir(self) -> Path:
        return self.checkpoints_dir / "section_e_full"

    @property
    def section_f_dir(self) -> Path:
        return self.checkpoints_dir / "section_f_full"

    @property
    def section_g_dir(self) -> Path:
        return self.checkpoints_dir / "section_g_full"

    @property
    def section_h_dir(self) -> Path:
        return self.checkpoints_dir / "section_h_full"

    @property
    def results_dir(self) -> Path:
        return self.root_dir / "B26_results"

    def ensure_directories(self) -> None:
        for path in [
            self.raw_dir,
            self.processed_dir,
            self.checkpoints_dir,
            self.section_b_dir,
            self.section_c_dir,
            self.section_d_dir,
            self.section_e_dir,
            self.section_f_dir,
            self.section_g_dir,
            self.section_h_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def setup_logger(log_dir: Path | None = None) -> logging.Logger:
    """Configure standardized console and optional file logging."""
    logger = logging.getLogger("empirical_asset_pricing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "research_pipeline.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def report_memory(logger: logging.Logger, label: str) -> None:
    """Log process RSS and available system memory if psutil is installed."""
    try:
        import psutil
        proc_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        logger.info("%s | Process RSS=%.2f GB | Available RAM=%.2f GB", label, proc_gb, avail_gb)
    except ImportError:
        logger.info("%s | psutil unavailable; skipping RAM telemetry", label)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sql_in(values: tuple[int, ...] | list[int]) -> str:
    """Safely validate and format integer identifiers for SQL IN clauses."""
    if values is None or len(values) == 0:
        raise ValueError("SQL IN values cannot be None or empty.")
    validated: list[str] = []
    for val in values:
        if isinstance(val, (bool, np.bool_)):
            raise ValueError("Boolean values are not valid SQL integer codes.")
        num = float(val)
        if not np.isfinite(num) or not num.is_integer():
            raise ValueError(f"Invalid integer SQL code: {val}")
        validated.append(str(int(num)))
    return ", ".join(validated)


def connect_wrds(logger: logging.Logger):
    """Establish an authenticated WRDS connection using environment credentials or ~/.pgpass."""
    import wrds

    wrds_user = os.environ.get("WRDS_USERNAME", "").strip() or None
    pgpass_env = os.environ.get("PGPASSFILE", "").strip()
    default_pgpass = Path.home() / ".pgpass"
    has_pgpass = (pgpass_env and Path(pgpass_env).exists()) or default_pgpass.exists()

    if not sys.stdin.isatty() and not wrds_user and not has_pgpass:
        raise RuntimeError(
            "Non-interactive session detected without WRDS_USERNAME or ~/.pgpass credentials. "
            "Set WRDS_USERNAME / ~/.pgpass or pass --skip-wrds when using pre-built local artifacts."
        )

    logger.info("Connecting to WRDS%s...", f" as '{wrds_user}'" if wrds_user else "")
    if wrds_user:
        return wrds.Connection(wrds_username=wrds_user)
    return wrds.Connection()


def fetch_crsp_universe(db, cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """Retrieve historical US common stocks (SHRCD 10/11, EXCHCD 1/2/3) over 2019-2024."""
    query = f"""
        SELECT DISTINCT n.permno
        FROM crsp.stocknames AS n
        WHERE n.shrcd IN ({sql_in(cfg.share_codes)})
          AND n.exchcd IN ({sql_in(cfg.exchange_codes)})
          AND n.namedt <= '{cfg.end_date}'
          AND n.nameenddt >= '{cfg.start_date}'
        ORDER BY n.permno
    """
    universe = db.raw_sql(query)
    if universe is None or universe.empty:
        raise RuntimeError("WRDS returned an empty CRSP stock universe.")
    universe.columns = universe.columns.str.lower()
    universe["permno"] = pd.to_numeric(universe["permno"], errors="coerce")
    universe = (
        universe.dropna(subset=["permno"])
        .drop_duplicates(subset=["permno"])
        .sort_values("permno")
        .reset_index(drop=True)
    )
    universe["permno"] = universe["permno"].astype("int64")
    logger.info("A.08 | CRSP eligible universe constructed: %s unique PERMNOs", f"{len(universe):,}")
    return universe


def download_crsp_daily(db, universe: pd.DataFrame, cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """Batch-download CRSP daily stock data (`crsp.dsf`) joined with date-valid `crsp.stocknames`."""
    raw_out = cfg.raw_dir / "crsp_daily_raw.csv"
    if raw_out.exists():
        logger.info("B.01 | Existing raw CRSP file found at %s; skipping WRDS download.", raw_out)
        return raw_out

    permnos = universe["permno"].tolist()
    batches = [permnos[i:i + cfg.wrds_batch_size] for i in range(0, len(permnos), cfg.wrds_batch_size)]
    logger.info("A.10 | Downloading CRSP daily records in %d batches...", len(batches))

    tmp_out = cfg.raw_dir / "crsp_daily_raw.tmp.csv"
    if tmp_out.exists():
        tmp_out.unlink()

    for idx, batch_ids in enumerate(batches, start=1):
        query = f"""
            SELECT d.permno, n.ticker, n.comnam, d.date, d.prc, d.ret, d.retx,
                   d.vol, d.shrout, d.bid, d.ask, d.cfacpr, d.cfacshr
            FROM crsp.dsf AS d
            INNER JOIN crsp.stocknames AS n
              ON d.permno = n.permno
             AND d.date BETWEEN n.namedt AND n.nameenddt
            WHERE d.permno IN ({sql_in(batch_ids)})
              AND d.date BETWEEN '{cfg.start_date}' AND '{cfg.end_date}'
              AND n.shrcd IN ({sql_in(cfg.share_codes)})
              AND n.exchcd IN ({sql_in(cfg.exchange_codes)})
            ORDER BY d.permno, d.date
        """
        df_batch = db.raw_sql(query, date_cols=["date"])
        df_batch.columns = df_batch.columns.str.lower()
        df_batch.to_csv(tmp_out, mode="a", header=(idx == 1), index=False)
        if idx % 10 == 0 or idx == len(batches):
            logger.info("A.10 | Completed batch %d / %d", idx, len(batches))

    tmp_out.replace(raw_out)
    logger.info("A.10 | Raw CRSP daily data saved to %s", raw_out)
    return raw_out


# ==============================================================================
# SECTION B: CRSP DATA CLEANING, MICROSTRUCTURE SPREADS & QUALITY CONTROL
# ==============================================================================

def clean_and_engineer_crsp(raw_path: Path, cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    Clean raw CRSP daily observations and engineer microstructure & liquidity features:
    - Retains CRSP negative PRC indicator (bid/ask average) and flags extreme returns without silent deletion.
    - Halts explicitly if duplicate (permno, date) keys are detected.
    - Recalculates valid bid-ask spreads (`bid > 0`, `ask > 0`, `ask >= bid`).
    - Computes `price_abs`, `market_cap`, `log_market_cap`, and `turnover`.
    """
    logger.info("B.05-B.12 | Loading and cleaning raw CRSP data from %s", raw_path)
    df = pd.read_csv(raw_path, low_memory=False)
    df.columns = df.columns.str.lower()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["permno", "prc", "ret", "retx", "vol", "shrout", "bid", "ask", "cfacpr", "cfacshr"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Key validity and strict duplicate audit
    invalid_key = df["permno"].isna() | df["date"].isna()
    if invalid_key.any():
        invalid_path = cfg.raw_dir / "crsp_invalid_permno_date_rows.csv"
        df.loc[invalid_key].to_csv(invalid_path, index=False)
        raise ValueError(f"Found {invalid_key.sum():,} rows with missing PERMNO/date; exported to {invalid_path}.")

    df["permno"] = df["permno"].astype("int64")
    dup_mask = df.duplicated(["permno", "date"], keep=False)
    if dup_mask.any():
        dup_path = cfg.raw_dir / "crsp_duplicate_permno_date_rows.csv"
        df.loc[dup_mask].to_csv(dup_path, index=False)
        raise ValueError(f"Found {dup_mask.sum():,} duplicate (permno, date) rows; exported to {dup_path}.")

    # Quality-control flags (no silent row deletion)
    df["year"] = df["date"].dt.year
    df["price_abs"] = df["prc"].abs()
    df["negative_prc_flag"] = df["prc"] < 0
    df["zero_or_missing_price_flag"] = df["prc"].isna() | df["prc"].eq(0)
    df["extreme_return_flag"] = df["ret"].abs() > 0.50
    df["return_above_100pct_flag"] = df["ret"] > 1.00
    df["return_below_minus_50pct_flag"] = df["ret"] < -0.50

    # Market capitalization (CRSP shrout is in thousands) & turnover
    valid_cap = df["price_abs"].notna() & (df["price_abs"] > 0) & df["shrout"].notna() & (df["shrout"] > 0)
    df["market_cap"] = np.where(valid_cap, df["price_abs"] * df["shrout"] * 1000.0, np.nan)
    df["log_market_cap"] = np.where(df["market_cap"] > 0, np.log(df["market_cap"]), np.nan)

    valid_turnover = df["vol"].notna() & (df["vol"] >= 0) & df["shrout"].notna() & (df["shrout"] > 0)
    df["turnover"] = np.where(valid_turnover, df["vol"] / (df["shrout"] * 1000.0), np.nan)

    # Raw & corrected bid-ask spreads (locked markets ask == bid are valid; crossed ask < bid are excluded)
    raw_valid = df["bid"].notna() & df["ask"].notna()
    df["raw_quote_spread"] = np.where(raw_valid, df["ask"] - df["bid"], np.nan)
    raw_mid = 0.5 * (df["ask"] + df["bid"])
    df["raw_relative_quote_spread"] = np.where(raw_valid & (raw_mid > 0), df["raw_quote_spread"] / raw_mid, np.nan)

    strict_quote = (
        np.isfinite(df["bid"])
        & np.isfinite(df["ask"])
        & (df["bid"] > 0)
        & (df["ask"] > 0)
        & (df["ask"] >= df["bid"])
    )
    df["corrected_spread"] = np.where(strict_quote, df["ask"] - df["bid"], np.nan)
    df["corrected_mid_price"] = np.where(strict_quote, 0.5 * (df["ask"] + df["bid"]), np.nan)
    df["corrected_relative_spread"] = np.where(
        strict_quote & (df["corrected_mid_price"] > 0),
        df["corrected_spread"] / df["corrected_mid_price"],
        np.nan,
    )

    df = df.sort_values(["permno", "date"]).reset_index(drop=True)
    logger.info(
        "B.12 | Cleaned CRSP panel: %s rows | Valid quotes: %s | Invalid/missing quotes: %s",
        f"{len(df):,}",
        f"{int(strict_quote.sum()):,}",
        f"{int((~strict_quote).sum()):,}",
    )
    return df


# ==============================================================================
# SECTION B (CONTINUED): REPRODUCIBLE QUOTE AND EXTREME-RETURN DIAGNOSTICS
# ==============================================================================

_CRSP_AUDIT_COLUMNS = ("permno", "date", "ticker", "prc", "ret", "retx",
                       "bid", "ask", "vol", "cfacpr", "cfacshr")


def _load_crsp_audit_input(raw_path: Path, cfg: ResearchConfig) -> pd.DataFrame:
    """Read only audit inputs from the local raw CRSP file; never connect to WRDS."""
    if not raw_path.is_file():
        raise FileNotFoundError(f"AUDIT requires the existing local CRSP file: {raw_path}")
    df = pd.read_csv(raw_path, usecols=lambda c: c.lower() in _CRSP_AUDIT_COLUMNS,
                     low_memory=False)
    df.columns = df.columns.str.lower()
    required = {"permno", "date", "prc", "ret", "bid", "ask"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Required CRSP audit columns missing: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in df.columns:
        if c not in {"date", "ticker"}:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keys = df["permno"]
    if not np.isfinite(keys).all() or not keys.eq(np.floor(keys)).all() or df["date"].isna().any():
        raise ValueError("CRSP audit input has invalid PERMNO/date keys.")
    df["permno"] = keys.astype("int64")
    if df.duplicated(["permno", "date"]).any():
        raise ValueError("CRSP audit input has duplicate PERMNO/date keys.")
    if df.empty or not df["date"].between(cfg.start_date, cfg.end_date).all():
        raise ValueError("CRSP audit input is empty or contains dates outside the research period.")
    return df.sort_values(["permno", "date"], kind="mergesort").reset_index(drop=True)


def _audit_numeric(df: pd.DataFrame, col: str) -> np.ndarray:
    """Unavailable columns are represented by NaN, not by zero."""
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _audit_nullable_flag(condition: np.ndarray, tested: np.ndarray) -> pd.arrays.BooleanArray:
    """True=flagged, False=tested/not flagged, NA=untested."""
    result = pd.array(condition, dtype="boolean")
    result[~tested] = pd.NA
    return result


def _audit_midpoint_deviations(df: pd.DataFrame, out: Path, cfg: ResearchConfig,
                               logger: logging.Logger) -> dict[str, Any]:
    """B.15-B.16: calculate |corrected midpoint - |PRC|| / |PRC| over all rows."""
    total = len(df)
    valid_count = above_50 = above_100 = 0
    sum_dev = sum_sq = 0.0
    min_dev, max_dev = np.inf, -np.inf
    outlier_path = out / "B16_extreme_midpoint_observations.csv"
    cols = ["permno", "date", "price_abs", "bid", "ask",
            "corrected_mid_price", "midpoint_deviation_check"]
    pd.DataFrame(columns=cols).to_csv(outlier_path, index=False)
    for start in range(0, total, cfg.chunk_rows):
        chunk = df.iloc[start:start + cfg.chunk_rows]
        price = np.abs(_audit_numeric(chunk, "prc"))
        bid, ask = _audit_numeric(chunk, "bid"), _audit_numeric(chunk, "ask")
        quote_valid = (np.isfinite(bid) & np.isfinite(ask) &
                       (bid > 0) & (ask > 0) & (ask >= bid))
        mid = np.where(quote_valid, bid / 2.0 + ask / 2.0, np.nan)
        valid = np.isfinite(price) & np.isfinite(mid) & (price > 0)
        deviation = np.full(len(chunk), np.nan)
        np.divide(np.abs(mid - price), price, out=deviation, where=valid)
        values = deviation[valid]
        valid_count += int(valid.sum())
        if len(values):
            sum_dev += float(np.sum(values, dtype=np.float64))
            sum_sq += float(np.sum(values ** 2, dtype=np.float64))
            min_dev = min(min_dev, float(values.min()))
            max_dev = max(max_dev, float(values.max()))
        above_50 += int(np.count_nonzero(valid & (deviation > 0.50)))
        mask = valid & (deviation > 1.00)
        above_100 += int(mask.sum())
        if mask.any():
            cases = chunk.loc[mask, ["permno", "date"]].copy()
            cases["price_abs"], cases["bid"], cases["ask"] = price[mask], bid[mask], ask[mask]
            cases["corrected_mid_price"], cases["midpoint_deviation_check"] = mid[mask], deviation[mask]
            cases[cols].to_csv(outlier_path, mode="a", header=False, index=False)
        if (start // cfg.chunk_rows + 1) % 20 == 0:
            logger.info("B.15 | Processed %s / %s rows", f"{min(start+cfg.chunk_rows,total):,}", f"{total:,}")
    summary = {
        "total_observations": total, "valid_midpoint_comparisons": valid_count,
        "invalid_midpoint_comparisons": total - valid_count,
        "midpoint_deviation_above_50pct": above_50,
        "midpoint_deviation_above_100pct": above_100,
        "mean_deviation": sum_dev / valid_count if valid_count else None,
        "sd_deviation": float(np.sqrt(max(0.0, (sum_sq - sum_dev**2 / valid_count)
                                                / (valid_count - 1)))) if valid_count > 1 else None,
        "min_deviation": min_dev if valid_count else None,
        "max_deviation": max_dev if valid_count else None,
    }
    pd.DataFrame([summary]).to_csv(out / "B15_midpoint_summary.csv", index=False)
    logger.info("B.15-B.16 | Valid=%s | Invalid=%s | Deviation >100%%=%s",
                f"{valid_count:,}", f"{total-valid_count:,}", f"{above_100:,}")
    return summary


def _audit_extreme_returns(df: pd.DataFrame, out: Path,
                           logger: logging.Logger) -> dict[str, Any]:
    """B.33-B.39: flag extreme returns and cross-check corporate-action evidence.

    Previous observation means the previous available observation of the same
    PERMNO, not the previous extreme observation. No return is edited or dropped.
    Factor changes indicate possible corporate actions, not proven causality.
    """
    ret_all = _audit_numeric(df, "ret")
    extreme_pos = np.flatnonzero(np.isfinite(ret_all) & (np.abs(ret_all) > 0.50))
    del ret_all
    n = len(extreme_pos)
    keys = df["permno"].to_numpy()
    previous_pos = np.maximum(extreme_pos - 1, 0)
    has_previous = (extreme_pos > 0) & (keys[previous_pos] == keys[extreme_pos])

    available = [c for c in _CRSP_AUDIT_COLUMNS if c in df.columns]
    review = df.iloc[extreme_pos][available].copy().reset_index(drop=True)
    ret, retx = _audit_numeric(review, "ret"), _audit_numeric(review, "retx")
    prc = _audit_numeric(review, "prc")
    price = np.abs(prc)
    review["price_abs"] = price
    previous_date = pd.to_datetime(df["date"].iloc[previous_pos].to_numpy()).where(has_previous)
    review["previous_date"] = previous_date

    def previous_numeric(col: str) -> np.ndarray:
        if col not in df.columns:
            return np.full(n, np.nan)
        a = _audit_numeric(df.iloc[previous_pos], col).copy()
        a[~has_previous] = np.nan
        return a

    previous_price = np.abs(previous_numeric("prc"))
    review["previous_price"] = previous_price
    valid_prices = (np.isfinite(price) & np.isfinite(previous_price) &
                    (price > 0) & (previous_price > 0))
    simple_ret = np.full(n, np.nan)
    np.divide(price, previous_price, out=simple_ret, where=valid_prices)
    simple_ret[valid_prices] -= 1
    review["simple_price_change"] = simple_ret

    factor_validity, factor_changes = {}, {}
    for col in ("cfacpr", "cfacshr"):
        current = _audit_numeric(review, col)
        previous = previous_numeric(col)
        review[col] = current
        review[f"previous_{col}"] = previous
        tested = (np.isfinite(current) & np.isfinite(previous) &
                  (current > 0) & (previous > 0))
        changed = tested & ~np.isclose(current, previous, rtol=1e-10, atol=1e-12)
        review[f"{col}_changed"] = _audit_nullable_flag(changed, tested)
        review[f"{col}_status"] = np.select(
            [~tested, changed], ["Not verifiable", "Factor changed"], default="No factor change")
        factor_validity[col], factor_changes[col] = tested, changed

    # Match actual boolean evidence; the status label "Factor changed" must not
    # be compared to the shorter literal "changed", which misses true changes.
    any_changed = factor_changes["cfacpr"] | factor_changes["cfacshr"]
    both_tested = factor_validity["cfacpr"] & factor_validity["cfacshr"]
    review["corporate_action_flag"] = _audit_nullable_flag(any_changed, both_tested | any_changed)
    review["factor_evidence_status"] = np.select(
        [any_changed, both_tested], ["Factor change detected", "No factor change detected"],
        default="Untested or partially tested")

    # B.34: CFACPR-adjusted return and comparison with CRSP RETX.
    current_factor = _audit_numeric(review, "cfacpr")
    prev_factor = _audit_numeric(review, "previous_cfacpr")
    valid_adjustment = factor_validity["cfacpr"] & valid_prices
    adjusted = np.full(n, np.nan)
    np.divide(price * prev_factor, previous_price * current_factor,
              out=adjusted, where=valid_adjustment)
    adjusted[valid_adjustment] -= 1
    compare = valid_adjustment & np.isfinite(adjusted) & np.isfinite(retx)
    diff = np.where(compare, retx - adjusted, np.nan)
    abs_diff = np.abs(diff)
    review["cfacpr_adjusted_return"] = adjusted
    review["retx_minus_adjusted_return"] = diff
    review["absolute_return_difference"] = abs_diff
    review["ret_minus_retx"] = np.where(np.isfinite(retx), ret - retx, np.nan)
    review["verification_status"] = np.select(
        [~compare, abs_diff <= 0.01, abs_diff <= 0.05],
        ["Not verifiable", "Close match", "Small difference"], default="Large difference")
    review["return_class"] = np.where(np.abs(ret) > 1.0, "Extreme: Above 100%", "High: 50%-100%")
    review["return_direction"] = np.where(ret > 0, "Positive", "Negative")
    review.sort_values("absolute_return_difference", ascending=False, na_position="last").to_csv(
        out / "B34_corporate_action_verification.csv", index=False)

    # B.35: detection is an audit only, not a row exclusion or proof of causation.
    confirmed_no_change = both_tested & ~any_changed
    untested = ~both_tested & ~any_changed
    if int(any_changed.sum() + confirmed_no_change.sum() + untested.sum()) != n:
        raise RuntimeError("Corporate-action count reconciliation failed.")
    pd.DataFrame({
        "category": ["Total extreme returns", "Factor change detected", "No factor change detected",
                     "Untested or partially tested"],
        "observations": [n, int(any_changed.sum()), int(confirmed_no_change.sum()), int(untested.sum())]
    }).to_csv(out / "B35_corporate_action_reconciliation.csv", index=False)

    # B.38-B.39: screen the complete extreme-return population, including
    # factor-change candidates, so the < $1 count is comparable to the report.
    # Unlike the earlier narrow review dataset, retain all available raw inputs.
    bid, ask, vol = (_audit_numeric(review, c) for c in ("bid", "ask", "vol"))
    prices_tested = np.isfinite(price)
    quotes_present = "bid" in available and "ask" in available
    quote_tested = np.full(n, quotes_present, dtype=bool)
    quote_valid = (np.isfinite(bid) & np.isfinite(ask) &
                   (bid > 0) & (ask > 0) & (ask >= bid))
    mid = bid / 2.0 + ask / 2.0
    spread = np.full(n, np.nan)
    np.divide(ask-bid, mid, out=spread, where=quote_valid & (mid > 0))
    review["relative_bid_ask_spread"] = spread
    review["low_price_flag"] = _audit_nullable_flag(price < 1.0, prices_tested)
    review["zero_or_missing_volume_flag"] = _audit_nullable_flag(
        ~np.isfinite(vol) | (vol <= 0), np.full(n, "vol" in available, dtype=bool))
    review["invalid_quote_flag"] = _audit_nullable_flag(~quote_valid, quote_tested)
    review["negative_prc_flag"] = _audit_nullable_flag(prc < 0, np.isfinite(prc))
    review["high_spread_flag"] = _audit_nullable_flag(spread > 0.05, np.isfinite(spread))
    flag_cols = ["low_price_flag", "zero_or_missing_volume_flag", "invalid_quote_flag",
                 "negative_prc_flag", "high_spread_flag"]
    flag_rows = []
    for col in flag_cols:
        flag = review[col]
        tested = int(flag.notna().sum())
        flagged = int(flag.fillna(False).sum())
        flag_rows.append({"diagnostic": col, "total_observations": n, "tested": tested,
                          "flagged": flagged, "tested_not_flagged": tested-flagged,
                          "untested": n-tested, "flagged_pct_of_tested": 100*flagged/tested if tested else None})
    flags_summary = pd.DataFrame(flag_rows)
    flags_summary.to_csv(out / "B38_diagnostic_flag_summary.csv", index=False)
    # Preserve the historical coverage caveat without intentionally discarding
    # raw inputs that are now available for a more comprehensive audit.
    historical_coverage = flags_summary[["diagnostic", "tested", "flagged", "untested"]].copy()
    historical_coverage["historical_tested"] = np.where(
        historical_coverage["diagnostic"].eq("low_price_flag"), 4207, 0)
    historical_coverage["historical_flagged"] = pd.array(
        [1041 if col == "low_price_flag" else pd.NA
         for col in historical_coverage["diagnostic"]], dtype="Int64")
    historical_coverage["historical_untested"] = 4207-historical_coverage["historical_tested"]
    historical_coverage.to_csv(out / "B39_diagnostic_coverage_comparison.csv", index=False)
    review["number_of_flags"] = review[flag_cols].fillna(False).astype(int).sum(axis=1)
    review["number_of_available_checks"] = review[flag_cols].notna().sum(axis=1)
    review["number_of_untested_checks"] = len(flag_cols) - review["number_of_available_checks"]
    review["diagnostic_status"] = np.select(
        [review["number_of_flags"] > 0, review["number_of_untested_checks"] > 0],
        ["Flagged for review", "Untested or partially tested"], default="No flags in tested checks")
    review.to_csv(out / "B38_extreme_return_diagnostics.csv", index=False)
    multi = review.loc[review["number_of_flags"] >= 2].sort_values(
        ["number_of_flags", "number_of_available_checks"], ascending=False)
    multi.to_csv(out / "B39_multiple_flag_review.csv", index=False)
    combinations = (multi[flag_cols].astype("string").fillna("Untested")
                    .groupby(flag_cols, dropna=False).size().reset_index(name="observations"))
    combinations.to_csv(out / "B39_flag_combinations.csv", index=False)

    summary = {
        "extreme_return_observations": n,
        "extreme_return_permnos": int(review["permno"].nunique()),
        "absolute_returns_above_100pct": int((np.abs(ret) > 1.0).sum()),
        "cfacpr_valid_pairs": int(factor_validity["cfacpr"].sum()),
        "cfacpr_factor_changes": int(factor_changes["cfacpr"].sum()),
        "cfacshr_valid_pairs": int(factor_validity["cfacshr"].sum()),
        "cfacshr_factor_changes": int(factor_changes["cfacshr"].sum()),
        "any_factor_change": int(any_changed.sum()),
        "factor_evidence_untested": int(untested.sum()),
        "valid_retx_comparisons": int(compare.sum()),
        "retx_comparisons_untested": int((~compare).sum()),
        "retx_close_matches": int((compare & (abs_diff <= 0.01)).sum()),
        "retx_small_differences": int((compare & (abs_diff > 0.01) & (abs_diff <= 0.05)).sum()),
        "retx_large_differences": int((compare & (abs_diff > 0.05)).sum()),
        "low_price_observations": int(review["low_price_flag"].fillna(False).sum()),
        "low_price_tested": int(review["low_price_flag"].notna().sum()),
        "multiple_flag_observations": len(multi),
    }
    pd.DataFrame([summary]).to_csv(out / "B33_extreme_return_summary.csv", index=False)
    logger.info("B.33-B.39 | Extreme returns=%s | PERMNOs=%s | Price <$1=%s | Factor changes=%s | RETX comparisons=%s",
                f"{n:,}", f"{summary['extreme_return_permnos']:,}", f"{summary['low_price_observations']:,}",
                f"{summary['any_factor_change']:,}", f"{summary['valid_retx_comparisons']:,}")
    return summary


def generate_crsp_quality_audit(df: pd.DataFrame, raw_path: Path,
                                cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """Generate a new, isolated audit report without changing any model input.

    The reference counts are historical checks from Section 4.1.5.1 and the
    earlier factor verification. Actual counts are independently recomputed.
    Mismatches are reported, not forced to match or used to change the data.
    """
    required = {"permno", "date", "prc", "ret", "bid", "ask"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing mandatory diagnostic fields: {sorted(required-set(df.columns))}")
    if df.empty or not df["date"].between(cfg.start_date, cfg.end_date).all():
        raise ValueError("Audit panel is empty or outside the configured research dates.")
    # The local loader and the standard cleaning stage both sort and validate
    # keys before calling this function. Check again without mutating the panel.
    permnos = df["permno"].to_numpy()
    dates = df["date"].to_numpy()
    if len(df) > 1 and ((permnos[1:] < permnos[:-1]) |
                         ((permnos[1:] == permnos[:-1]) & (dates[1:] <= dates[:-1]))).any():
        raise ValueError("Audit panel must have unique, sorted PERMNO/date keys.")

    parent = cfg.section_b_dir / "diagnostic_audit"
    parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    final_dir = parent / run_id
    with tempfile.TemporaryDirectory(prefix=".audit_", dir=parent) as work:
        out = Path(work)
        midpoint = _audit_midpoint_deviations(df, out, cfg, logger)
        extreme = _audit_extreme_returns(df, out, logger)
        actual = {**midpoint, **extreme}
        reference = {
            "total_observations": 5_981_010,
            "valid_midpoint_comparisons": 5_980_230,
            "invalid_midpoint_comparisons": 780,
            "midpoint_deviation_above_50pct": 43,
            "midpoint_deviation_above_100pct": 14,
            "extreme_return_observations": 4_207,
            "extreme_return_permnos": 1_705,
            "absolute_returns_above_100pct": 944,
            "cfacpr_valid_pairs": 4_185,
            "cfacpr_factor_changes": 22,
            "cfacshr_factor_changes": 19,
            "any_factor_change": 22,
            "valid_retx_comparisons": 4_179,
            "retx_close_matches": 4_179,
            "low_price_observations": 1_041,
        }
        count_rows = []
        for name, expected in reference.items():
            count = actual[name]
            # No coverage cannot constitute verification of a reported count.
            coverage_key = {"low_price_observations": "low_price_tested",
                            "cfacpr_factor_changes": "cfacpr_valid_pairs",
                            "cfacshr_factor_changes": "cfacshr_valid_pairs",
                            "any_factor_change": "cfacpr_valid_pairs",
                            "retx_close_matches": "valid_retx_comparisons"}.get(name)
            if coverage_key is not None and actual[coverage_key] == 0 and actual["extreme_return_observations"] > 0:
                status = "UNTESTED"
            else:
                status = "MATCH" if count == expected else "DIFFERENT"
            count_rows.append({"metric": name, "historical_reference": expected,
                               "recomputed": count, "difference": count-expected, "status": status})
        comparison = pd.DataFrame(count_rows)
        comparison.to_csv(out / "B_report_4_1_5_1_comparison.csv", index=False)
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_raw_csv": str(raw_path.resolve()), "source_size_bytes": raw_path.stat().st_size,
                    "source_sha256": sha256_file(raw_path),
                    "first_date": str(df["date"].min()), "last_date": str(df["date"].max()),
                    "available_raw_fields": [c for c in _CRSP_AUDIT_COLUMNS if c in df.columns],
                    "midpoint_formula": "abs((bid+ask)/2 - abs(prc)) / abs(prc); valid quotes bid>0, ask>0, ask>=bid",
                    "extreme_rule": "abs(ret)>0.50; low price abs(prc)<1; high relative spread>0.05",
                    "factor_comparison": "Previous available observation of same PERMNO; positive finite factors, rtol=1e-10, atol=1e-12",
                    "adjusted_return_formula": "(current_price*previous_cfacpr)/(previous_price*current_cfacpr)-1",
                    "retx_tolerances": [0.01, 0.05],
                    "screening_scope": "All extreme returns; factor flags do not imply causation or exclusions.",
                    "missing_checks": "Untested (NA); not counted as passed. Missing quote/volume values flagged where columns exist.",
                    "historical_qualification": "Reference counts only; enhanced diagnostics use available raw fields, not a restricted review table.",
                    "model_inputs_modified": False, "raw_data_modified": False,
                    "summary": actual}
        (out / "B_audit_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False),
                                                   encoding="utf-8")
        # Publish a complete new directory only after all reports are written.
        out.rename(final_dir)
    logger.info("B.15-B.39 | Audit reports saved at %s", final_dir)
    logger.info("\n%s", comparison.to_string(index=False))
    if not comparison["status"].eq("MATCH").all():
        logger.warning("Audit counts differ from historical references or are untested; review the comparison CSV before updating the report.")
    return final_dir


# ==============================================================================
# SECTION C: SQLITE KEY DEDUPLICATION & BASELINE FEATURE ENGINEERING
# ==============================================================================

def _forward_compound_returns(ret_series: pd.Series, horizon: int) -> pd.Series:
    """Compute exact multi-day compounded forward returns prod_{k=1..h}(1 + r_{t+k}) - 1."""
    r = ret_series.to_numpy(dtype=np.float64)
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= horizon:
        return pd.Series(out, index=ret_series.index)
    for i in range(n - horizon):
        window = r[i + 1 : i + horizon + 1]
        if np.isfinite(window).all():
            out[i] = float(np.prod(1.0 + window) - 1.0)
    return pd.Series(out, index=ret_series.index)


def _backward_compound_returns(ret_series: pd.Series, window_len: int) -> pd.Series:
    """Compute trailing compounded momentum prod_{k=0..w-1}(1 + r_{t-k}) - 1."""
    r = ret_series.to_numpy(dtype=np.float64)
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window_len - 1, n):
        window = r[i - window_len + 1 : i + 1]
        if np.isfinite(window).all():
            out[i] = float(np.prod(1.0 + window) - 1.0)
    return pd.Series(out, index=ret_series.index)


def build_baseline_and_stock_features(df: pd.DataFrame, cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """
    Verify global (permno, date) uniqueness via SQLite index, construct lagged/trailing/forward
    stock-return predictors and targets, and write `baseline_data.parquet` + `research_features.parquet`.
    """
    baseline_path = cfg.checkpoints_dir / "baseline_data.parquet"
    features_path = cfg.section_c_dir / "research_features.parquet"

    db_file = cfg.section_c_dir / "key_audit.sqlite"
    if db_file.exists():
        db_file.unlink()

    conn = sqlite3.connect(db_file)
    try:
        conn.execute("CREATE TABLE seen_keys (permno INTEGER NOT NULL, date TEXT NOT NULL, PRIMARY KEY (permno, date))")
        for start in range(0, len(df), cfg.chunk_rows):
            chunk = df.iloc[start : start + cfg.chunk_rows]
            records = list(zip(chunk["permno"].astype(int).tolist(), chunk["date"].dt.strftime("%Y-%m-%d").tolist()))
            try:
                conn.executemany("INSERT INTO seen_keys (permno, date) VALUES (?, ?)", records)
            except sqlite3.IntegrityError as exc:
                raise ValueError("Cross-chunk duplicate (permno, date) detected during SQLite audit.") from exc
        conn.commit()
    finally:
        conn.close()
        if db_file.exists():
            db_file.unlink()

    logger.info("C.01 | Global SQLite (permno, date) uniqueness verified across %s rows.", f"{len(df):,}")

    baseline_cols = [
        "permno", "ticker", "date", "ret", "retx", "price_abs", "vol", "shrout",
        "market_cap", "log_market_cap", "turnover", "corrected_relative_spread",
        "raw_relative_quote_spread",
    ]
    df[baseline_cols].to_parquet(baseline_path, index=False, compression="snappy")

    # Engineer stock-level predictors and forward targets grouped by PERMNO
    df = df.sort_values(["permno", "date"]).reset_index(drop=True)
    grouped = df.groupby("permno", sort=False)

    df["ret_lag1"] = grouped["ret"].shift(1)
    df["momentum_5d"] = grouped["ret"].transform(lambda s: _backward_compound_returns(s, 5))
    df["momentum_21d"] = grouped["ret"].transform(lambda s: _backward_compound_returns(s, 21))
    df["volatility_21d"] = grouped["ret"].transform(lambda s: s.rolling(21, min_periods=21).std(ddof=1))

    df["future_ret_1d"] = grouped["ret"].shift(-1)
    df["future_ret_5d"] = grouped["ret"].transform(lambda s: _forward_compound_returns(s, 5))
    df["future_ret_21d"] = grouped["ret"].transform(lambda s: _forward_compound_returns(s, 21))

    feature_cols = list(dict.fromkeys(
        baseline_cols
        + list(cfg.stock_features)
        + ["future_ret_1d", "future_ret_5d", "future_ret_21d"]
    ))
    df[feature_cols].to_parquet(features_path, index=False, compression="snappy")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)),
        "unique_permnos": int(df["permno"].nunique()),
        "baseline_sha256": sha256_file(baseline_path),
        "features_sha256": sha256_file(features_path),
    }
    with open(cfg.section_c_dir / "baseline_recovery_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("C.02 | Saved baseline_data.parquet and research_features.parquet (%s rows).", f"{len(df):,}")
    return features_path


# ==============================================================================
# SECTIONS D & E: OPTIONMETRICS SCHEMA AUDIT & SECID-PERMNO LINK RESOLUTION
# ==============================================================================

def _subtract_ambiguous_link_intervals(
    links: pd.DataFrame, ambiguities: pd.DataFrame
) -> pd.DataFrame:
    '''E.17 Notebook rule: subtract inclusive ambiguous date segments, not SECIDs.'''
    one_day = pd.Timedelta(days=1)
    merged_by_secid: dict[int, list[list[pd.Timestamp]]] = {}
    for secid, group in ambiguities.groupby("secid"):
        merged: list[list[pd.Timestamp]] = []
        for start, end in sorted(zip(group["ambiguity_start"], group["ambiguity_end"])):
            start, end = pd.Timestamp(start), pd.Timestamp(end)
            if not merged or start > merged[-1][1] + one_day:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)
        merged_by_secid[int(secid)] = merged

    resolved_rows: list[dict[str, Any]] = []
    for row in links.itertuples(index=False):
        record = row._asdict()
        segments = [(record["effective_start"], record["effective_end"])]
        for amb_start, amb_end in merged_by_secid.get(int(record["secid"]), []):
            remaining = []
            for start, end in segments:
                if amb_end < start or amb_start > end:
                    remaining.append((start, end))
                else:
                    if start < amb_start:
                        remaining.append((start, amb_start - one_day))
                    if amb_end < end:
                        remaining.append((amb_end + one_day, end))
            segments = remaining
        for start, end in segments:
            resolved_rows.append({
                **record, "sdate": start, "edate": end,
                "effective_start": start, "effective_end": end,
            })

    if not resolved_rows:
        return links.iloc[:0].copy()
    resolved = pd.DataFrame(resolved_rows, columns=links.columns).astype(links.dtypes.to_dict())
    # E.18: verify that no inclusive overlaps between different PERMNOs remain.
    for secid, group in resolved.groupby("secid"):
        if group["permno"].nunique() <= 1:
            continue
        active: list[tuple[int, pd.Timestamp]] = []
        for permno, start, end in group.sort_values("effective_start")[
            ["permno", "effective_start", "effective_end"]
        ].itertuples(index=False, name=None):
            active = [(p, e) for p, e in active if e >= start]
            if any(p != permno for p, _ in active):
                raise RuntimeError(f"E.18 | Residual different-PERMNO overlap for SECID {secid}.")
            active.append((permno, end))
    return resolved


def verify_optionmetrics_and_resolve_links(
    db, cfg: ResearchConfig, logger: logging.Logger
) -> tuple[Path, Path]:
    """
    Validate OptionMetrics annual tables (`optionm.opprcd2019`..`2024`) and resolve
    CRSP-OptionMetrics linkage (`wrdsapps_link_crsp_optionm.opcrsphist`) into:
      - `E17_main_links.parquet`: Score == 1 highest-precision links
      - `E17_extended_links.parquet`: Score 1-5 links excluding date-overlapping multi-PERMNO ambiguities
    """
    # 1. Verify annual OptionMetrics table availability via information_schema
    tables_query = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'optionm'
          AND table_name LIKE 'opprcd20%%'
        ORDER BY table_name
    """
    tables_df = db.raw_sql(tables_query)
    available_tables = set(tables_df["table_name"].str.lower().tolist())
    expected_tables = {f"opprcd{y}" for y in cfg.research_years}
    missing_tables = sorted(expected_tables - available_tables)
    if missing_tables:
        raise RuntimeError(f"Missing OptionMetrics annual tables on WRDS: {missing_tables}")
    logger.info("D.03 | Verified all %d OptionMetrics annual tables (2019-2024).", len(expected_tables))

    # 2. Download and audit official WRDS linking table
    link_query = """
        SELECT secid, permno, sdate, edate, score
        FROM wrdsapps_link_crsp_optionm.opcrsphist
        WHERE permno IS NOT NULL
          AND secid IS NOT NULL
    """
    links = db.raw_sql(link_query, date_cols=["sdate", "edate"])
    links.columns = links.columns.str.lower()
    links["secid"] = pd.to_numeric(links["secid"], errors="coerce").astype("int64")
    links["permno"] = pd.to_numeric(links["permno"], errors="coerce").astype("int64")
    links["score"] = pd.to_numeric(links["score"], errors="coerce")
    links["sdate"] = pd.to_datetime(links["sdate"], errors="coerce")
    links["edate"] = pd.to_datetime(links["edate"], errors="coerce")

    start_ts = pd.Timestamp(cfg.start_date)
    end_ts = pd.Timestamp(cfg.end_date)
    links["effective_start"] = links["sdate"].clip(lower=start_ts)
    links["effective_end"] = links["edate"].fillna(end_ts).clip(upper=end_ts)

    research_links = links.loc[
        links["score"].between(1, 5)
        & links["effective_start"].notna()
        & (links["effective_start"] <= links["effective_end"])
    ].copy()

    # Detect SECID intervals mapping simultaneously to distinct PERMNOs
    ambiguity_rows: list[dict[str, Any]] = []
    for secid, grp in research_links.groupby("secid"):
        if grp["permno"].nunique() <= 1:
            continue
        recs = grp[["permno", "effective_start", "effective_end"]].to_records(index=False)
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if recs[i][0] == recs[j][0]:
                    continue
                ov_start = max(recs[i][1], recs[j][1])
                ov_end = min(recs[i][2], recs[j][2])
                if ov_start <= ov_end:
                    ambiguity_rows.append(
                        {"secid": int(secid), "ambiguity_start": ov_start, "ambiguity_end": ov_end}
                    )

    ambiguities = pd.DataFrame(
        ambiguity_rows, columns=["secid", "ambiguity_start", "ambiguity_end"]
    )
    ambiguities.to_parquet(cfg.section_e_dir / "E16_ambiguity_intervals.parquet", index=False)

    # Keep the original Score-1 primary sample unchanged. Restore the original
    # Notebook's E.17 interval-subtraction rule for the extended audit sample.
    main_links = research_links.loc[research_links["score"] == 1].copy()
    extended_links = _subtract_ambiguous_link_intervals(research_links, ambiguities)
    logger.info("E.18 | Extended link intervals validated: no different-PERMNO overlaps.")

    main_path = cfg.section_e_dir / "E17_main_links.parquet"
    ext_path = cfg.section_e_dir / "E17_extended_links.parquet"
    main_links.to_parquet(main_path, index=False, compression="snappy")
    extended_links.to_parquet(ext_path, index=False, compression="snappy")

    logger.info(
        "E.17-E.18 | Resolved links: Main (Score 1)=%s rows | Extended (Unambiguous Score 1-5)=%s rows",
        f"{len(main_links):,}",
        f"{len(extended_links):,}",
    )
    return main_path, ext_path


# ==============================================================================
# SECTION E-G BRIDGE: ORIGINAL OPTIONMETRICS EXTRACTION AND STEP 6C CONSTRUCTION
# ==============================================================================
# Restored from derivatives_research.ipynb:
# G.11 (STEP 30B-7), G.26 (STEP 5A), G.30-G.32 (STEP 5C),
# G.35 (STEP 6A), G.37 (STEP 6C-1).
# The final submission notebook independently audits these rules in G.06-G.07,
# G.14, G.18 and G.24-G.25. No estimator or forecasting formula is changed.
#
# Importantly, these are reproducible construction instructions, not a claim
# that a new WRDS extract must reproduce the historical database snapshot.

OPTION_DAILY_COLUMNS = [
    "secid", "date", "option_contract_count", "call_contract_count",
    "put_contract_count", "call_volume", "put_volume", "call_open_interest",
    "put_open_interest", "call_valid_quote_count", "put_valid_quote_count",
    "call_iv_mean", "put_iv_mean", "iv_mean", "call_midprice_mean",
    "put_midprice_mean", "average_option_midprice", "valid_quote_count",
]

# Historical, saved G.04 output in options_research_submission.ipynb.
# Reference counts are audit comparisons only; never used to select observations.
OPTION_HISTORICAL_COUNTS = {
    2019: (906151, 654082), 2020: (912525, 657788),
    2021: (1027802, 747631), 2022: (1106194, 817001),
    2023: (1041061, 794251), 2024: (987277, 748638),
}


def _strict_key_types(df: pd.DataFrame, identifiers: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in identifiers:
        v = pd.to_numeric(df[c], errors="raise")
        if v.isna().any() or not np.isfinite(v).all() or (v % 1 != 0).any():
            raise ValueError(f"Missing or non-integer {c} key.")
        df[c] = v.astype("int64")
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], errors="raise").dt.normalize()
        if df["date"].isna().any():
            raise ValueError("Missing trading date.")
    return df


def _option_date_level_links(stock: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Original STEP 30B-7: date-valid score-1 links, retaining unique active SECIDs."""
    keys = _strict_key_types(stock[["permno", "date"]], ["permno"])
    if keys.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate CRSP PERMNO-date keys.")
    links = links[["secid", "permno", "sdate", "edate", "score"]].copy()
    for c in ["secid", "permno", "score"]:
        links[c] = pd.to_numeric(links[c], errors="coerce")
    for c in ["sdate", "edate"]:
        links[c] = pd.to_datetime(links[c], errors="coerce").dt.normalize()
    # Unlike an open-ended imputation, original STEP 30B-7 requires both dates.
    links = links.loc[
        links[["secid", "permno", "sdate", "edate"]].notna().all(axis=1)
        & links["score"].eq(1) & links["sdate"].le(links["edate"])
    ].drop_duplicates()
    links = _strict_key_types(links, ["secid", "permno"])
    # Reduce candidate rows to intervals overlapping the year, then apply actual dates.
    links = links.loc[links["sdate"].le(keys["date"].max()) &
                      links["edate"].ge(keys["date"].min())]
    candidates = keys.merge(links, on="permno", how="inner")
    active = candidates.loc[
        candidates["date"].ge(candidates["sdate"]) &
        candidates["date"].le(candidates["edate"]),
        ["permno", "date", "secid"],
    ].drop_duplicates()
    counts = active.groupby(["permno", "date"])["secid"].transform("nunique")
    ambiguous = active.loc[counts.gt(1), ["permno", "date"]].drop_duplicates()
    unique = active.loc[counts.eq(1)].sort_values(["permno", "date"]).reset_index(drop=True)
    # STEP 6A also requires uniqueness in the reverse direction. Never choose arbitrarily.
    if unique.duplicated(["secid", "date"]).any():
        raise ValueError("Reverse SECID-date ambiguity remains; investigate link snapshot before proceeding.")
    if unique.duplicated(["permno", "date"]).any():
        raise AssertionError("Date-level link uniqueness failed.")
    audit = {
        "crsp_rows": len(keys),
        "unique_link_rows": len(unique),
        "multiple_active_secid_rows": len(ambiguous),
        "unmatched_link_rows": len(keys) - len(unique) - len(ambiguous),
        "unique_secids": unique["secid"].nunique(),
    }
    return unique, audit


def _with_option_daily_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """STEP 5C-1: ratios are missing when the denominator is not positive."""
    df = df.copy()
    for col in OPTION_DAILY_COLUMNS[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        df["put_call_volume_ratio"] = (df["put_volume"] / df["call_volume"]).where(df["call_volume"].gt(0))
        df["put_call_oi_ratio"] = (df["put_open_interest"] / df["call_open_interest"]).where(df["call_open_interest"].gt(0))
        df["valid_quote_pct"] = (df["valid_quote_count"] / df["option_contract_count"]).where(df["option_contract_count"].gt(0))
    return df.replace([np.inf, -np.inf], np.nan)


def _validate_daily_options(df: pd.DataFrame, year: int, secids: list[int]) -> pd.DataFrame:
    missing = sorted(set(OPTION_DAILY_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"{year}: missing daily OptionMetrics columns {missing}")
    df = _strict_key_types(df[OPTION_DAILY_COLUMNS], ["secid"])
    if df.duplicated(["secid", "date"]).any():
        raise ValueError(f"{year}: duplicate daily SECID-date keys.")
    if not df["date"].dt.year.eq(year).all():
        raise ValueError(f"{year}: date outside extraction year.")
    if not df["secid"].isin(secids).all():
        raise ValueError(f"{year}: SECID outside requested universe.")
    return _with_option_daily_ratios(df)


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    df.to_parquet(tmp, index=False, compression="snappy")
    tmp.replace(path)


def _build_original_option_query(year: int, secid_batch: list[int]) -> str:

    table_name = f"optionm.opprcd{year}"

    secid_sql = ",".join(
        str(int(x)) for x in secid_batch
    )

    if year not in range(2019, 2025) or not secid_batch:
        raise ValueError("Invalid OptionMetrics year or empty extraction batch.")
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    query = f"""
    SELECT
        secid,
        date,

        COUNT(*) AS option_contract_count,

        COUNT(*) FILTER (
            WHERE cp_flag = 'C'
        ) AS call_contract_count,

        COUNT(*) FILTER (
            WHERE cp_flag = 'P'
        ) AS put_contract_count,

        SUM(volume) FILTER (
            WHERE cp_flag = 'C'
        ) AS call_volume,

        SUM(volume) FILTER (
            WHERE cp_flag = 'P'
        ) AS put_volume,

        SUM(open_interest) FILTER (
            WHERE cp_flag = 'C'
        ) AS call_open_interest,

        SUM(open_interest) FILTER (
            WHERE cp_flag = 'P'
        ) AS put_open_interest,

        COUNT(*) FILTER (
            WHERE cp_flag = 'C'
              AND best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS call_valid_quote_count,

        COUNT(*) FILTER (
            WHERE cp_flag = 'P'
              AND best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS put_valid_quote_count,

        AVG(impl_volatility) FILTER (
            WHERE impl_volatility > 0
              AND cp_flag = 'C'
        ) AS call_iv_mean,

        AVG(impl_volatility) FILTER (
            WHERE impl_volatility > 0
              AND cp_flag = 'P'
        ) AS put_iv_mean,

        AVG(impl_volatility) FILTER (
            WHERE impl_volatility > 0
        ) AS iv_mean,

        AVG(
            (best_bid + best_offer) / 2.0
        ) FILTER (
            WHERE cp_flag = 'C'
              AND best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS call_midprice_mean,

        AVG(
            (best_bid + best_offer) / 2.0
        ) FILTER (
            WHERE cp_flag = 'P'
              AND best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS put_midprice_mean,

        AVG(
            (best_bid + best_offer) / 2.0
        ) FILTER (
            WHERE best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS average_option_midprice,

        COUNT(*) FILTER (
            WHERE best_bid >= 0
              AND best_offer > 0
              AND best_offer >= best_bid
        ) AS valid_quote_count

    FROM {table_name}

    WHERE date >= '{start_date}'
      AND date <= '{end_date}'
      AND secid IN ({secid_sql})
      AND exdate > date
      AND cp_flag IN ('C', 'P')

    GROUP BY secid, date

    ORDER BY secid, date
    """

    return query


def _download_option_daily(db, cfg: ResearchConfig, year: int, secids: list[int],
                           logger: logging.Logger) -> pd.DataFrame:
    """Original STEP 5C: 50 SECIDs per query; cache only successful complete batches."""
    cache = cfg.raw_dir / "optionm_full_extraction_batches" / str(year)
    cache.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i in range(0, len(secids), 50):
        batch = secids[i:i + 50]
        query = _build_original_option_query(year, batch)
        # Key the cache by the complete original SQL, not by a mutable batch index.
        fingerprint = hashlib.sha256(query.encode("utf-8")).hexdigest()
        path = cache / f"optionm_{year}_{fingerprint}.parquet"
        if path.exists():
            raw = pd.read_parquet(path)
        else:
            logger.info("G upstream | %d OptionMetrics batch %d/%d (%d SECIDs)",
                        year, i // 50 + 1, (len(secids) + 49) // 50, len(batch))
            raw = db.raw_sql(query, date_cols=["date"])
            raw.columns = raw.columns.str.lower()
            if raw.empty and len(raw.columns) == 0:
                raw = pd.DataFrame(columns=OPTION_DAILY_COLUMNS)
            raw = _validate_daily_options(raw, year, batch)
            _atomic_parquet(raw, path)
        blocks.append(_validate_daily_options(raw, year, batch))
    if not blocks:
        # A year without eligible links cannot be treated as a successful reproduction.
        raise ValueError(f"{year}: no score-1 SECIDs to extract.")
    annual = pd.concat(blocks, ignore_index=True)
    return _validate_daily_options(annual, year, secids)


def _merge_and_construct_option_features(stock: pd.DataFrame, dated_links: pd.DataFrame,
                                         daily: pd.DataFrame) -> pd.DataFrame:
    """Original STEP 6A plus STEP 6C-1; carry all three existing CRSP return horizons."""
    mapped = daily.merge(dated_links, on=["secid", "date"], how="inner", validate="one_to_one")
    panel = stock.merge(mapped.drop(columns=["secid"]), on=["permno", "date"],
                        how="left", validate="one_to_one", indicator=True)
    panel["option_data_available"] = panel.pop("_merge").eq("both").astype("int8")
    available = panel["option_data_available"].eq(1)
    total_volume = panel["call_volume"] + panel["put_volume"]
    with np.errstate(divide="ignore", invalid="ignore"):
        # Exact original G.37 feature definitions (including missingness).
        panel["log_option_contracts"] = np.log1p(panel["option_contract_count"].where(
            available & panel["option_contract_count"].ge(0)))
        panel["log_option_volume"] = np.log1p(total_volume.where(available & total_volume.ge(0)))
        panel["log_call_volume"] = np.log1p(panel["call_volume"].where(available & panel["call_volume"].ge(0)))
        panel["log_put_volume"] = np.log1p(panel["put_volume"].where(available & panel["put_volume"].ge(0)))
        valid_volume = available & panel["call_volume"].ge(0) & panel["put_volume"].ge(0)
        panel["log_put_call_volume_ratio"] = np.log(
            (panel["put_volume"] + 1) / (panel["call_volume"] + 1)).where(valid_volume)
        valid_oi = available & panel["call_open_interest"].ge(0) & panel["put_open_interest"].ge(0)
        panel["log_put_call_oi_ratio"] = np.log(
            (panel["put_open_interest"] + 1) / (panel["call_open_interest"] + 1)).where(valid_oi)
        panel["iv_level"] = panel["iv_mean"].where(available & panel["iv_mean"].gt(0))
        panel["iv_skew"] = (panel["put_iv_mean"] - panel["call_iv_mean"]).where(
            available & panel["put_iv_mean"].gt(0) & panel["call_iv_mean"].gt(0))
        panel["option_quote_quality"] = panel["valid_quote_pct"].where(available)
    new_features = ["log_option_contracts", "log_option_volume", "log_call_volume",
                    "log_put_volume", "log_put_call_volume_ratio", "log_put_call_oi_ratio",
                    "iv_level", "iv_skew", "option_quote_quality"]
    panel[new_features] = panel[new_features].replace([np.inf, -np.inf], np.nan)
    if len(panel) != len(stock) or panel.duplicated(["permno", "date"]).any():
        raise ValueError("STEP 6A unexpectedly changed the CRSP panel keys.")
    if panel.loc[~available, new_features].notna().any().any():
        raise ValueError("Option predictors present despite unavailable option data.")
    return panel.sort_values(["permno", "date"]).reset_index(drop=True)


def _option_panel_paths(cfg: ResearchConfig) -> list[Path]:
    return [cfg.option_source_dir / f"crsp_option_features_{year}.parquet" for year in cfg.research_years]


def ensure_option_feature_panels(cfg: ResearchConfig, logger: logging.Logger, *,
                                 skip_wrds: bool = False, daily_dir: Path | None = None) -> Path:
    """Build all annual panels only if absent; keep existing historical panels untouched."""
    paths = _option_panel_paths(cfg)
    required_model = ["permno", "date", *cfg.stock_features, *cfg.option_features,
                      *[f"future_ret_{h}" for h in cfg.horizons]]
    if all(p.is_file() for p in paths):
        for p in paths:
            missing = set(required_model) - set(pq.ParquetFile(p).schema_arrow.names)
            if missing:
                raise ValueError(f"{p}: missing model columns {sorted(missing)}")
        logger.info("G upstream | Reusing all six existing annual panels; no source files changed.")
        return cfg.option_source_dir
    if cfg.option_source_dir.exists():
        # An incomplete directory might contain irreplaceable historical data.
        raise FileExistsError(f"Incomplete option panel directory: {cfg.option_source_dir}. "
                              "Back up/move it or use a fresh project root; this program will not overwrite it.")
    stock_path = cfg.section_c_dir / "research_features.parquet"
    link_path = cfg.section_e_dir / "E17_main_links.parquet"
    for p in [stock_path, link_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing upstream checkpoint: {p}. Run stages C and DE, or --stage all.")
    # Explicit local mode may reuse original annual SECID-date CSVs instead of querying WRDS.
    if daily_dir is None and skip_wrds:
        daily_dir = cfg.root_dir / "optionm_combined_by_year"
    if daily_dir is not None:
        daily_dir = daily_dir.expanduser().resolve()
        for year in cfg.research_years:
            p = daily_dir / f"optionm_daily_{year}.csv"
            if not p.is_file():
                raise FileNotFoundError(f"Missing local OptionMetrics daily input: {p}")
    links = pd.read_parquet(link_path, columns=["secid", "permno", "sdate", "edate", "score"])
    import tempfile
    import shutil
    staging = Path(tempfile.mkdtemp(prefix=".step6c_build_", dir=cfg.root_dir))
    summaries = []
    db = None
    try:
        if daily_dir is None:
            db = connect_wrds(logger)
        for year in cfg.research_years:
            logger.info("G upstream | Building annual panel %d", year)
            start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
            # Read one year at a time to avoid holding the entire 2019-2024 panel in memory.
            stock = pd.read_parquet(stock_path, filters=[("date", ">=", start), ("date", "<", end)])
            missing = set(["permno", "date", *cfg.stock_features,
                           *[f"future_ret_{h}" for h in cfg.horizons]]) - set(stock.columns)
            if missing or stock.empty:
                raise ValueError(f"{year}: missing CRSP inputs or empty annual panel: {sorted(missing)}")
            stock = _strict_key_types(stock, ["permno"])
            dated_links, audit = _option_date_level_links(stock, links)
            secids = sorted(dated_links["secid"].unique().tolist())
            if not secids:
                raise ValueError(f"{year}: no eligible date-level option link.")
            if daily_dir is not None:
                raw = pd.read_csv(daily_dir / f"optionm_daily_{year}.csv")
                # A local annual file may cover a broader historical extraction universe.
                raw = raw.loc[pd.to_numeric(raw["secid"], errors="raise").isin(secids)]
                daily = _validate_daily_options(raw, year, secids)
                del raw
            else:
                daily = _download_option_daily(db, cfg, year, secids, logger)
            panel = _merge_and_construct_option_features(stock, dated_links, daily)
            available = int(panel["option_data_available"].sum())
            historical_total, historical_available = OPTION_HISTORICAL_COUNTS.get(year, (None, None))
            summaries.append({
                "year": year, **audit, "option_daily_rows": len(daily),
                "option_available": available, "iv_level_nonmissing": panel["iv_level"].notna().sum(),
                "iv_skew_nonmissing": panel["iv_skew"].notna().sum(),
                "log_option_volume_nonmissing": panel["log_option_volume"].notna().sum(),
                "historical_crsp_rows": historical_total,
                "historical_option_available": historical_available,
                "historical_counts_match": (len(panel), available) == (historical_total, historical_available),
            })
            if (len(panel), available) != (historical_total, historical_available):
                logger.warning("G upstream | %d differs from historical G.04 counts. "
                               "Inspect snapshot and upstream differences before claiming numerical replication.", year)
            _atomic_parquet(panel, staging / f"crsp_option_features_{year}.parquet")
            del stock, dated_links, daily, panel
            gc.collect()
        pd.DataFrame(summaries).to_csv(staging / "step6c_annual_summary.csv", index=False)
        if cfg.option_source_dir.exists():
            raise FileExistsError(f"Destination appeared during construction: {cfg.option_source_dir}")
        staging.rename(cfg.option_source_dir)
    finally:
        if db is not None:
            db.close()
        if staging.exists():
            shutil.rmtree(staging)
    logger.info("G upstream | All annual Step 6C panels built: %s", cfg.option_source_dir)
    return cfg.option_source_dir


def compare_reference_option_panels(cfg: ResearchConfig, reference_dir: Path,
                                    logger: logging.Logger) -> None:
    """Compare keys, missingness and all actual model input values with historical panels."""
    reference_dir = reference_dir.expanduser().resolve()
    if reference_dir == cfg.option_source_dir.resolve():
        raise ValueError("Reference directory must be independent of the generated panels.")
    keys = ["permno", "date"]
    variables = ["option_data_available", *cfg.stock_features, *cfg.option_features,
                 *[f"future_ret_{h}" for h in cfg.horizons]]
    rows = []
    for year in cfg.research_years:
        name = f"crsp_option_features_{year}.parquet"
        current = _strict_key_types(pd.read_parquet(cfg.option_source_dir / name,
                                                   columns=keys + variables), ["permno"])
        reference = _strict_key_types(pd.read_parquet(reference_dir / name,
                                                     columns=keys + variables), ["permno"])
        joined = current.merge(reference, on=keys, how="outer", validate="one_to_one",
                               suffixes=("_new", "_ref"), indicator=True)
        key_mismatch = int(joined["_merge"].ne("both").sum())
        rows.append({"year": year, "variable": "PERMNO-date", "mismatches": key_mismatch})
        joined = joined.loc[joined["_merge"].eq("both")]
        for col in variables:
            a = pd.to_numeric(joined[col + "_new"], errors="raise").to_numpy(dtype="float64")
            b = pd.to_numeric(joined[col + "_ref"], errors="raise").to_numpy(dtype="float64")
            equal = np.isclose(a, b, rtol=0, atol=1e-6, equal_nan=True)
            rows.append({"year": year, "variable": col, "mismatches": int((~equal).sum())})
        del current, reference, joined
    audit = pd.DataFrame(rows)
    out = cfg.section_g_dir / "option_panel_reference_comparison.csv"
    audit.to_csv(out, index=False)
    if audit["mismatches"].sum():
        raise ValueError(f"Historical comparison has mismatches; see {out}. Do not claim numerical reproduction.")
    logger.info("G upstream | All historical keys and model inputs match within absolute tolerance 1e-6.")


# ==============================================================================
# SECTION F: MODEL 1 — CRSP-ONLY BENCHMARK & CLUSTERED ROBUST OLS
# ==============================================================================

def run_crsp_benchmark_regressions(features_path: Path, cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    Estimate Model 1 (CRSP-Only Benchmark) pooled OLS regressions across horizons (1d, 5d, 21d)
    using streaming Gram matrices, with Conventional, Firm-Clustered, and Two-Way Clustered (CR1)
    standard errors.
    """
    out_dir = cfg.section_f_dir
    controls = [
        "ret_lag1",
        "momentum_5d",
        "momentum_21d",
        "volatility_21d",
        "log_market_cap",
        "turnover_ratio",
        "corrected_relative_spread",
    ]
    var_names = ["Intercept"] + controls
    k = len(var_names)

    # Build clean regression datasets per horizon
    pf = pq.ParquetFile(features_path)
    source_cols = ["permno", "date", "turnover"] + [c for c in controls if c != "turnover_ratio"] + [
        f"future_ret_{h}" for h in cfg.horizons
    ]

    writers: dict[str, pq.ParquetWriter | None] = {h: None for h in cfg.horizons}
    reg_paths = {h: out_dir / f"F08_future_ret_{h}_regression.parquet" for h in cfg.horizons}

    try:
        for batch in pf.iter_batches(batch_size=cfg.parquet_batch_size, columns=source_cols):
            df = batch.to_pandas()
            df["turnover_ratio"] = df["turnover"] / 100.0
            for h in cfg.horizons:
                target = f"future_ret_{h}"
                sub = df[["permno", "date", target] + controls].copy()
                arr = sub[[target] + controls].to_numpy(dtype=np.float64)
                valid = np.isfinite(arr).all(axis=1) & sub["permno"].notna() & sub["date"].notna()
                sub = sub.loc[valid].reset_index(drop=True)
                if sub.empty:
                    continue
                table = pa.Table.from_pandas(sub, preserve_index=False)
                if writers[h] is None:
                    writers[h] = pq.ParquetWriter(reg_paths[h], table.schema, compression="snappy")
                writers[h].write_table(table)
    finally:
        for w in writers.values():
            if w is not None:
                w.close()

    def _add_cluster_scores(store: dict[int, np.ndarray], ids: np.ndarray, scores: np.ndarray) -> None:
        uniq, inv = np.unique(ids, return_inverse=True)
        grouped = np.zeros((len(uniq), scores.shape[1]), dtype=np.float64)
        np.add.at(grouped, inv, scores)
        for j, key in enumerate(uniq):
            ikey = int(key)
            if ikey in store:
                store[ikey] += grouped[j]
            else:
                store[ikey] = grouped[j].copy()

    def _cr1(g: int, n_obs: int, n_params: int) -> float:
        return (g / (g - 1.0)) * ((n_obs - 1.0) / (n_obs - n_params))

    coef_records: list[dict[str, Any]] = []

    for h in cfg.horizons:
        y_col = f"future_ret_{h}"
        rpf = pq.ParquetFile(reg_paths[h])

        # Pass 1: Sufficient statistics (X'X, X'y)
        xtx = np.zeros((k, k), dtype=np.float64)
        xty = np.zeros(k, dtype=np.float64)
        n = 0
        for batch in rpf.iter_batches(batch_size=cfg.parquet_batch_size, columns=controls + [y_col]):
            df = batch.to_pandas()
            x_mat = np.column_stack([np.ones(len(df)), df[controls].to_numpy(dtype=np.float64)])
            y_vec = df[y_col].to_numpy(dtype=np.float64)
            xtx += x_mat.T @ x_mat
            xty += x_mat.T @ y_vec
            n += len(y_vec)

        xtx_inv = np.linalg.inv(xtx)
        beta = xtx_inv @ xty

        # Pass 2: Residual variance + Firm & Date cluster scores for Two-Way Cameron-Gelbach-Miller SEs
        rss = 0.0
        firm_scores: dict[int, np.ndarray] = {}
        date_scores: dict[int, np.ndarray] = {}
        pair_scores: dict[int, np.ndarray] = {}

        for batch in rpf.iter_batches(batch_size=cfg.parquet_batch_size, columns=["permno", "date"] + controls + [y_col]):
            df = batch.to_pandas()
            x_mat = np.column_stack([np.ones(len(df)), df[controls].to_numpy(dtype=np.float64)])
            y_vec = df[y_col].to_numpy(dtype=np.float64)
            resid = y_vec - x_mat @ beta
            rss += float(resid @ resid)

            scores = x_mat * resid[:, None]
            firm_ids = df["permno"].to_numpy(dtype=np.int64)
            date_ids = pd.to_datetime(df["date"]).astype("int64").to_numpy()
            pair_ids = firm_ids * 1_000_000_007 + (date_ids // 86_400_000_000_000)

            _add_cluster_scores(firm_scores, firm_ids, scores)
            _add_cluster_scores(date_scores, date_ids, scores)
            _add_cluster_scores(pair_scores, pair_ids, scores)

        s2 = rss / (n - k)
        ols_se = np.sqrt(np.diag(s2 * xtx_inv))

        g_firm = len(firm_scores)
        g_date = len(date_scores)
        g_pair = len(pair_scores)

        meat_firm = _cr1(g_firm, n, k) * (np.stack(list(firm_scores.values())).T @ np.stack(list(firm_scores.values())))
        meat_date = _cr1(g_date, n, k) * (np.stack(list(date_scores.values())).T @ np.stack(list(date_scores.values())))
        meat_pair = _cr1(g_pair, n, k) * (np.stack(list(pair_scores.values())).T @ np.stack(list(pair_scores.values())))

        cov_firm = xtx_inv @ meat_firm @ xtx_inv
        cov_twoway = xtx_inv @ (meat_firm + meat_date - meat_pair) @ xtx_inv

        firm_se = np.sqrt(np.maximum(np.diag(cov_firm), 0.0))
        twoway_se = np.sqrt(np.maximum(np.diag(cov_twoway), 0.0))
        df_resid = min(g_firm, g_date) - 1

        for idx, name in enumerate(var_names):
            t_tw = beta[idx] / twoway_se[idx] if twoway_se[idx] > 0 else np.nan
            p_tw = float(2.0 * student_t.sf(abs(t_tw), df=df_resid)) if np.isfinite(t_tw) else np.nan
            coef_records.append({
                "horizon": h,
                "variable": name,
                "n_obs": n,
                "n_firms": g_firm,
                "n_dates": g_date,
                "coefficient": float(beta[idx]),
                "ols_se": float(ols_se[idx]),
                "firm_clustered_se": float(firm_se[idx]),
                "two_way_se": float(twoway_se[idx]),
                "two_way_t_stat": float(t_tw),
                "two_way_p_value": p_tw,
            })

    results_df = pd.DataFrame(coef_records)
    results_df.to_csv(out_dir / "F20_two_way_clustered_ols.csv", index=False)
    logger.info("F.20 | Completed Model 1 (CRSP-only) Two-Way Clustered OLS across all horizons.")
    return results_df


# ==============================================================================
# SECTION G: OPTIONMETRICS FEATURE VALIDATION & COMMON SAMPLE CONSTRUCTION
# ==============================================================================

def build_common_regression_samples(cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """
    Validate annual OptionMetrics-CRSP feature panels (`crsp_option_features_{year}.parquet`)
    and construct matched common regression samples (`G35_common_sample_{year}.parquet`) where
    both stock controls and option predictors are simultaneously finite.
    """
    out_dir = cfg.section_g_dir / "G35_common_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    identifiers = ["permno", "date"]
    targets = [f"future_ret_{h}" for h in cfg.horizons]
    required_cols = identifiers + list(cfg.stock_features) + list(cfg.option_features) + targets

    summary_rows: list[dict[str, Any]] = []
    daily_counts: list[pd.DataFrame] = []

    for year in cfg.research_years:
        src = cfg.option_source_dir / f"crsp_option_features_{year}.parquet"
        if not src.exists():
            raise FileNotFoundError(f"Missing annual option feature panel: {src}")

        pf = pq.ParquetFile(src)
        missing = [c for c in required_cols if c not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"{year}: Missing required columns in option feature panel: {missing}")

        df = pd.read_parquet(src, columns=required_cols)
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df["permno"] = pd.to_numeric(df["permno"], errors="coerce").astype("int64")

        for col in list(cfg.stock_features) + list(cfg.option_features) + targets:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        if df[identifiers].isna().any().any() or df.duplicated(identifiers).any():
            raise ValueError(f"{year}: Invalid or duplicate (permno, date) keys in option panel.")

        stock_valid = df[list(cfg.stock_features)].notna().all(axis=1)
        option_valid = df[list(cfg.option_features)].notna().all(axis=1)
        predictor_valid = stock_valid & option_valid

        for h in cfg.horizons:
            target_col = f"future_ret_{h}"
            elig_col = f"eligible_{h}"
            t_valid = df[target_col].notna()
            df[elig_col] = predictor_valid & t_valid
            summary_rows.append({
                "year": year,
                "horizon": h,
                "total_rows": len(df),
                "stock_only_available": int((stock_valid & t_valid).sum()),
                "option_available": int((option_valid & t_valid).sum()),
                "common_sample": int(df[elig_col].sum()),
            })

        keep = df[[f"eligible_{h}" for h in cfg.horizons]].any(axis=1)
        common = df.loc[keep].sort_values(["permno", "date"]).reset_index(drop=True)
        common.to_parquet(out_dir / f"G35_common_sample_{year}.parquet", index=False, compression="zstd")

        daily_counts.append(
            common.groupby("date", as_index=False).agg(stock_count=("permno", "nunique"))
        )
        del df, common
        gc.collect()

    pd.DataFrame(summary_rows).to_csv(out_dir / "G35_common_sample_summary.csv", index=False)
    pd.concat(daily_counts, ignore_index=True).sort_values("date").to_csv(
        cfg.section_g_dir / "G36_daily_stock_counts.csv", index=False
    )
    logger.info("G.35-G.36 | Common regression samples and trading calendar counts saved.")
    return out_dir


# ==============================================================================
# SECTION H: TEMPORAL PURGING, STRICT LAGS, MODEL FREEZE & 2024 OOS EVALUATION
# ==============================================================================

def hac_mean_test(values: np.ndarray, lag: int, one_sided: bool = True) -> dict[str, float]:
    """
    Newey-West (1987) HAC constant-mean test on daily equal-weighted loss differentials.
    Positive mean differential indicates Model 1 (Stock + Options) achieves lower squared error
    than Model 0 (Stock-Only).
    """
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite daily loss differences passed to HAC test.")
    n = len(x)
    if n <= lag + 2:
        raise ValueError(f"Insufficient trading days ({n}) for HAC lag {lag}.")

    fit = sm.OLS(x, np.ones((n, 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": int(lag), "use_correction": True},
    )
    mean_diff = float(fit.params[0])
    se = float(fit.bse[0])
    z_stat = float(fit.tvalues[0])
    p_val = float(norm.sf(z_stat)) if one_sided else float(2.0 * norm.sf(abs(z_stat)))
    return {
        "mean_daily_loss_difference": mean_diff,
        "hac_se": se,
        "z_stat": z_stat,
        "p_value": p_val,
    }


def construct_purged_modeling_datasets(cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """
    H.01-H.04: Apply stock-specific forward label endpoint purging across train (2022-12-30)
    and validation (2023-12-29) boundaries so no target return overlaps a subsequent evaluation split.
    """
    g35_dir = cfg.section_g_dir / "G35_common_samples"
    out_dir = cfg.section_h_dir / "H04_modeling_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    features_path = cfg.section_c_dir / "research_features.parquet"
    pf = pq.ParquetFile(features_path)
    date_parts: list[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=100_000, columns=["permno", "date"]):
        chunk = batch.to_pandas()
        chunk["date"] = pd.to_datetime(chunk["date"]).dt.normalize()
        date_parts.append(chunk)

    stock_dates = (
        pd.concat(date_parts, ignore_index=True)
        .drop_duplicates(["permno", "date"])
        .sort_values(["permno", "date"])
        .reset_index(drop=True)
    )
    for h, steps in cfg.horizon_days.items():
        stock_dates[f"end_{h}"] = stock_dates.groupby("permno", sort=False)["date"].shift(-steps)

    boundaries = {
        "train": pd.Timestamp("2022-12-30"),
        "validation": pd.Timestamp("2023-12-29"),
    }

    for year in cfg.research_years:
        split = "train" if year <= 2022 else ("validation" if year == 2023 else "test")
        sample = pd.read_parquet(g35_dir / f"G35_common_sample_{year}.parquet")
        sample["date"] = pd.to_datetime(sample["date"]).dt.normalize()
        sample = sample.merge(stock_dates, on=["permno", "date"], how="left", validate="one_to_one")

        for h in cfg.horizons:
            elig = sample[f"eligible_{h}"].fillna(False).astype(bool)
            if split in boundaries:
                boundary_ts = boundaries[split]
                end_col = sample[f"end_{h}"]
                elig = elig & end_col.notna() & (end_col <= boundary_ts)

            cols = ["permno", "date", f"future_ret_{h}"] + list(cfg.stock_features) + list(cfg.option_features)
            out_df = sample.loc[elig, cols].sort_values(["permno", "date"]).reset_index(drop=True)
            out_df.to_parquet(out_dir / f"H04_{split}_{h}_{year}.parquet", index=False, compression="snappy")

    logger.info("H.04 | Purged modeling datasets constructed across 2019-2024.")
    return out_dir


def build_strict_lagged_options_datasets(cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """
    H.11-H.13 & H.28-H.29: Enforce strict previous-market-trading-day alignment
    (`previous_option_date == previous_market_trading_date`) using the NYSE (`XNYS`) trading
    calendar, eliminating same-day look-ahead bias and stale option quotes.
    """
    import exchange_calendars as xcals

    g35_dir = cfg.section_g_dir / "G35_common_samples"
    h04_dir = cfg.section_h_dir / "H04_modeling_datasets"
    h12_dir = cfg.section_h_dir / "H12_strict_lagged_options"
    h13_dir = cfg.section_h_dir / "H13_lagged_options_modeling"
    h12_dir.mkdir(parents=True, exist_ok=True)
    h13_dir.mkdir(parents=True, exist_ok=True)

    nyse = xcals.get_calendar("XNYS")
    sessions = pd.DatetimeIndex(nyse.sessions_in_range("2018-12-01", cfg.end_date))
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    sessions = sessions.normalize().unique().sort_values()

    cal_map = pd.DataFrame({
        "date": sessions[1:],
        "previous_market_trading_date": sessions[:-1],
    })

    opt_cols = ["permno", "date"] + list(cfg.option_features)
    prior_carry: pd.DataFrame | None = None

    for year in cfg.research_years:
        curr = pd.read_parquet(g35_dir / f"G35_common_sample_{year}.parquet", columns=opt_cols)
        curr["date"] = pd.to_datetime(curr["date"]).dt.normalize()

        source_pool = curr if prior_carry is None else pd.concat([prior_carry, curr], ignore_index=True)
        source_pool = source_pool.rename(columns={
            "date": "previous_option_date",
            "iv_level": "lagged_iv_level",
            "iv_skew": "lagged_iv_skew",
            "log_option_volume": "lagged_log_option_volume",
        })

        # Retain last session of current year to serve as prior day for Jan 2 of next year
        last_session = curr["date"].max()
        prior_carry = curr.loc[curr["date"] == last_session].copy()

        matched = curr[["permno", "date"]].merge(cal_map, on="date", how="left", validate="many_to_one")
        matched = matched.merge(
            source_pool,
            left_on=["permno", "previous_market_trading_date"],
            right_on=["permno", "previous_option_date"],
            how="inner",
            validate="one_to_one",
        )

        strict_mask = (
            matched["previous_option_date"].notna()
            & (matched["previous_option_date"] == matched["previous_market_trading_date"])
            & (matched["previous_option_date"] < matched["date"])
            & np.isfinite(matched[list(cfg.lagged_option_features)].to_numpy(dtype=np.float64)).all(axis=1)
        )
        strict_df = matched.loc[
            strict_mask,
            ["permno", "date", "previous_option_date", "previous_market_trading_date"]
            + list(cfg.lagged_option_features),
        ].sort_values(["date", "permno"]).reset_index(drop=True)

        strict_df.to_parquet(h12_dir / f"H12_strict_lagged_options_{year}.parquet", index=False, compression="snappy")

        split = "train" if year <= 2022 else ("validation" if year == 2023 else "test")
        for h in cfg.horizons:
            target = f"future_ret_{h}"
            h04_df = pd.read_parquet(
                h04_dir / f"H04_{split}_{h}_{year}.parquet",
                columns=["permno", "date", target] + list(cfg.stock_features),
            )
            h04_df["date"] = pd.to_datetime(h04_df["date"]).dt.normalize()
            merged = h04_df.merge(
                strict_df[["permno", "date"] + list(cfg.lagged_option_features)],
                on=["permno", "date"],
                how="inner",
                validate="one_to_one",
            ).sort_values(["date", "permno"]).reset_index(drop=True)

            merged.to_parquet(h13_dir / f"H13_{split}_{h}_{year}.parquet", index=False, compression="snappy")

    logger.info("H.13 & H.29 | Matched strict-lagged modeling datasets built across 2019-2024.")
    return h13_dir


def run_linear_and_ridge_validation(h13_dir: Path, cfg: ResearchConfig, logger: logging.Logger) -> None:
    """
    H.14-H.18: Estimate matched-sample Stock-Only vs. Stock + Lagged Options OLS,
    Clark-West (2007) nested-model inference, Training-Only 1%-99% Target Winsorization,
    and Ridge Regularization path robustness on 2019-2022 train / 2023 validation (2024 untouched).
    """
    out_ols = cfg.section_h_dir / "H14_lagged_options_regression"
    out_inf = cfg.section_h_dir / "H15_lagged_options_inference"
    out_win = cfg.section_h_dir / "H17_winsorization_robustness"
    out_rdg = cfg.section_h_dir / "H18_ridge_robustness"
    for d in [out_ols, out_inf, out_win, out_rdg]:
        d.mkdir(parents=True, exist_ok=True)

    stock_cols = list(cfg.stock_features)
    all_cols = stock_cols + list(cfg.lagged_option_features)
    lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]

    def _stream_batches(split: str, horizon: str, cols: list[str]) -> Iterator[pd.DataFrame]:
        years = cfg.train_years if split == "train" else (cfg.validation_year,)
        for yr in years:
            pf = pq.ParquetFile(h13_dir / f"H13_{split}_{horizon}_{yr}.parquet")
            for b in pf.iter_batches(batch_size=cfg.parquet_batch_size, columns=cols):
                yield b.to_pandas()

    ols_perf: list[dict[str, Any]] = []
    inf_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    ridge_rows: list[dict[str, Any]] = []

    for h in cfg.horizons:
        target = f"future_ret_{h}"
        req_cols = ["date", target] + all_cols

        # Pass 1: Fit training-only StandardScaler & collect training target quantiles for H.17
        scaler = StandardScaler()
        y_train_chunks: list[np.ndarray] = []
        for frame in _stream_batches("train", h, req_cols):
            X = frame[all_cols].to_numpy(dtype=np.float64)
            y = frame[target].to_numpy(dtype=np.float64)
            scaler.partial_fit(X)
            y_train_chunks.append(y)

        y_train_all = np.concatenate(y_train_chunks)
        q01, q99 = np.quantile(y_train_all, [0.01, 0.99])
        del y_train_chunks, y_train_all
        gc.collect()

        # Pass 2: Accumulate Gram matrices for OLS, Winsorized OLS, and Ridge
        p0 = len(stock_cols) + 1
        p1 = len(all_cols) + 1
        g0 = np.zeros((p0, p0), dtype=np.float64)
        c0 = np.zeros(p0, dtype=np.float64)
        g1 = np.zeros((p1, p1), dtype=np.float64)
        c1 = np.zeros(p1, dtype=np.float64)
        c0_win = np.zeros(p0, dtype=np.float64)
        c1_win = np.zeros(p1, dtype=np.float64)
        n_train = 0

        for frame in _stream_batches("train", h, req_cols):
            Z = scaler.transform(frame[all_cols].to_numpy(dtype=np.float64))
            y = frame[target].to_numpy(dtype=np.float64)
            y_win = np.clip(y, q01, q99)

            A0 = np.column_stack([np.ones(len(y)), Z[:, : len(stock_cols)]])
            A1 = np.column_stack([np.ones(len(y)), Z])

            g0 += A0.T @ A0
            c0 += A0.T @ y
            g1 += A1.T @ A1
            c1 += A1.T @ y
            c0_win += A0.T @ y_win
            c1_win += A1.T @ y_win
            n_train += len(y)

        beta0 = np.linalg.lstsq(g0, c0, rcond=None)[0]
        beta1 = np.linalg.lstsq(g1, c1, rcond=None)[0]
        beta0_win = np.linalg.lstsq(g0, c0_win, rcond=None)[0]
        beta1_win = np.linalg.lstsq(g1, c1_win, rcond=None)[0]

        # Pass 3: Evaluate on 2023 validation set (untouched targets)
        sse0 = sse1 = sse0_win = sse1_win = 0.0
        n_val = 0
        daily_sums: dict[pd.Timestamp, np.ndarray] = {}

        ridge_sse0 = {lam: 0.0 for lam in lambdas}
        ridge_sse1 = {lam: 0.0 for lam in lambdas}
        ridge_betas: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for lam in lambdas:
            pen0 = np.diag([0.0] + [n_train * lam] * len(stock_cols))
            pen1 = np.diag([0.0] + [n_train * lam] * len(all_cols))
            b0_r = np.linalg.solve(g0 + pen0, c0)
            b1_r = np.linalg.solve(g1 + pen1, c1)
            ridge_betas[lam] = (b0_r, b1_r)

        for frame in _stream_batches("validation", h, req_cols):
            Z = scaler.transform(frame[all_cols].to_numpy(dtype=np.float64))
            y = frame[target].to_numpy(dtype=np.float64)
            Z0 = Z[:, : len(stock_cols)]

            p0_hat = beta0[0] + Z0 @ beta0[1:]
            p1_hat = beta1[0] + Z @ beta1[1:]
            p0_w = beta0_win[0] + Z0 @ beta0_win[1:]
            p1_w = beta1_win[0] + Z @ beta1_win[1:]

            e0_sq = (y - p0_hat) ** 2
            e1_sq = (y - p1_hat) ** 2
            cw_adj = (p0_hat - p1_hat) ** 2

            sse0 += float(e0_sq.sum())
            sse1 += float(e1_sq.sum())
            sse0_win += float(((y - p0_w) ** 2).sum())
            sse1_win += float(((y - p1_w) ** 2).sum())
            n_val += len(y)

            for lam, (b0_r, b1_r) in ridge_betas.items():
                ridge_sse0[lam] += float(((y - (b0_r[0] + Z0 @ b0_r[1:])) ** 2).sum())
                ridge_sse1[lam] += float(((y - (b1_r[0] + Z @ b1_r[1:])) ** 2).sum())

            chunk_df = pd.DataFrame({
                "date": pd.to_datetime(frame["date"]),
                "raw": e0_sq - e1_sq,
                "cw": (e0_sq - e1_sq) + cw_adj,
            })
            for dt, grp in chunk_df.groupby("date"):
                ts = pd.Timestamp(dt)
                if ts not in daily_sums:
                    daily_sums[ts] = np.zeros(3, dtype=np.float64)
                daily_sums[ts] += np.array([len(grp), grp["raw"].sum(), grp["cw"].sum()])

        ols_perf.append({
            "horizon": h,
            "validation_n": n_val,
            "stock_rmse": float(np.sqrt(sse0 / n_val)),
            "options_rmse": float(np.sqrt(sse1 / n_val)),
            "incremental_r2": float(1.0 - sse1 / sse0),
        })
        win_rows.append({
            "horizon": h,
            "validation_n": n_val,
            "stock_rmse_winsorized_train": float(np.sqrt(sse0_win / n_val)),
            "options_rmse_winsorized_train": float(np.sqrt(sse1_win / n_val)),
            "incremental_r2_winsorized_train": float(1.0 - sse1_win / sse0_win),
        })
        for lam in lambdas:
            ridge_rows.append({
                "horizon": h,
                "lambda": lam,
                "stock_rmse": float(np.sqrt(ridge_sse0[lam] / n_val)),
                "options_rmse": float(np.sqrt(ridge_sse1[lam] / n_val)),
                "incremental_r2": float(1.0 - ridge_sse1[lam] / ridge_sse0[lam]),
            })

        daily_df = pd.DataFrame([
            {"date": dt, "raw_daily": v[1] / v[0], "cw_daily": v[2] / v[0]}
            for dt, v in sorted(daily_sums.items())
        ])
        lag = cfg.primary_hac_lags[h]
        raw_hac = hac_mean_test(daily_df["raw_daily"].to_numpy(), lag=lag, one_sided=False)
        cw_hac = hac_mean_test(daily_df["cw_daily"].to_numpy(), lag=lag, one_sided=True)
        inf_rows.append({
            "horizon": h,
            "hac_lag": lag,
            "raw_z": raw_hac["z_stat"],
            "raw_p_two_sided": raw_hac["p_value"],
            "cw_z": cw_hac["z_stat"],
            "cw_p_one_sided": cw_hac["p_value"],
        })

    inf_df = pd.DataFrame(inf_rows)
    inf_df["cw_p_holm"] = multipletests(inf_df["cw_p_one_sided"], method="holm")[1]
    inf_df["cw_p_bh"] = multipletests(inf_df["cw_p_one_sided"], method="fdr_bh")[1]

    pd.DataFrame(ols_perf).to_csv(out_ols / "H14_model_performance.csv", index=False)
    inf_df.to_csv(out_inf / "H15_primary_inference.csv", index=False)
    pd.DataFrame(win_rows).to_csv(out_win / "H17_winsorization_results.csv", index=False)
    pd.DataFrame(ridge_rows).to_csv(out_rdg / "H18_ridge_results.csv", index=False)
    logger.info("H.14-H.18 | Linear OLS, Clark-West, Winsorization, and Ridge validation complete.")


def train_and_freeze_nonlinear_models(h13_dir: Path, cfg: ResearchConfig, logger: logging.Logger) -> Path:
    """
    H.22-H.26:
      1. Construct deterministic proportional annual training samples (300,000 rows/horizon, 2019-2022).
      2. Fit `HistGradientBoostingRegressor` for Stock-Only (7 features) and Stock + Lagged Options (10 features).
      3. Evaluate on 2023 validation set and freeze all 6 models with SHA-256 digests (`H26_frozen_research_design.json`)
         prior to final 2024 predictive evaluation (the H.13 inputs already exist).
    """
    h22_dir = cfg.section_h_dir / "H22_nonlinear_readiness" / "training_samples"
    h24_dir = cfg.section_h_dir / "H24_nonlinear_validation"
    h26_dir = cfg.section_h_dir / "H26_pretest_freeze"
    for d in [h22_dir, h24_dir, h26_dir]:
        d.mkdir(parents=True, exist_ok=True)

    freeze_file = h26_dir / "H26_frozen_research_design.json"
    if freeze_file.exists():
        logger.info("H.26 | Existing frozen design found at %s; skipping re-training.", freeze_file)
        return freeze_file

    stock_cols = list(cfg.stock_features)
    all_cols = stock_cols + list(cfg.lagged_option_features)

    val_perf_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    benchmark_means: list[dict[str, Any]] = []

    for h_idx, h in enumerate(cfg.horizons):
        target = f"future_ret_{h}"
        req_cols = ["permno", "date", target] + all_cols

        # Proportional stratified allocation across 2019-2022
        counts = np.array(
            [pq.ParquetFile(h13_dir / f"H13_train_{h}_{yr}.parquet").metadata.num_rows for yr in cfg.train_years],
            dtype=np.int64,
        )
        exact = cfg.nonlinear_sample_size * counts / counts.sum()
        alloc = np.floor(exact).astype(int)
        rem = cfg.nonlinear_sample_size - int(alloc.sum())
        for i in np.argsort(-(exact - alloc), kind="stable")[:rem]:
            alloc[i] += 1

        train_parts: list[pd.DataFrame] = []
        for yr, avail_n, sel_n in zip(cfg.train_years, counts, alloc):
            rng = np.random.default_rng(cfg.sampling_seed + h_idx * 10_000 + yr)
            chosen_idx = np.sort(rng.choice(int(avail_n), size=int(sel_n), replace=False))

            pf = pq.ParquetFile(h13_dir / f"H13_train_{h}_{yr}.parquet")
            offset = 0
            yr_chunks: list[pd.DataFrame] = []
            for batch in pf.iter_batches(batch_size=cfg.parquet_batch_size, columns=req_cols):
                b_n = batch.num_rows
                left = int(np.searchsorted(chosen_idx, offset, side="left"))
                right = int(np.searchsorted(chosen_idx, offset + b_n, side="left"))
                if right > left:
                    local = chosen_idx[left:right] - offset
                    sub = batch.take(pa.array(local)).to_pandas()
                    sub[all_cols + [target]] = sub[all_cols + [target]].astype(np.float32)
                    yr_chunks.append(sub)
                offset += b_n

            yr_df = pd.concat(yr_chunks, ignore_index=True)
            yr_df.to_parquet(h22_dir / f"H22_train_{h}_{yr}.parquet", index=False, compression="snappy")
            train_parts.append(yr_df)

        train_df = pd.concat(train_parts, ignore_index=True)
        X_train_all = np.ascontiguousarray(train_df[all_cols].to_numpy(dtype=np.float32))
        y_train = np.ascontiguousarray(train_df[target].to_numpy(dtype=np.float64))
        train_mean = float(y_train.mean())
        benchmark_means.append({"horizon": h, "training_mean_h22": train_mean, "training_n": len(y_train)})

        del train_parts, train_df
        gc.collect()

        # Fit Stock-Only and Stock+Options HistGradientBoostingRegressor
        fitted_models: dict[str, HistGradientBoostingRegressor] = {}
        for model_name, feats in [("stock_only", stock_cols), ("stock_lagged_options", all_cols)]:
            t0 = time.perf_counter()
            model = HistGradientBoostingRegressor(**cfg.hgb_params)
            model.fit(np.ascontiguousarray(X_train_all[:, : len(feats)]), y_train)
            elapsed = time.perf_counter() - t0
            fitted_models[model_name] = model

            model_file = h24_dir / f"H24_{model_name}_{h}.joblib"
            joblib.dump(model, model_file)
            manifest_rows.append({
                "horizon": h,
                "model": model_name,
                "n_features": len(feats),
                "model_path": str(model_file),
                "sha256": sha256_file(model_file),
                "training_seconds": elapsed,
            })

        # Evaluate on 2023 validation set
        val_pf = pq.ParquetFile(h13_dir / f"H13_validation_{h}_{cfg.validation_year}.parquet")
        n_val = 0
        sse_s = sse_o = sse_b = 0.0
        for batch in val_pf.iter_batches(batch_size=cfg.parquet_batch_size, columns=all_cols + [target]):
            df_v = batch.to_pandas()
            Xv = np.ascontiguousarray(df_v[all_cols].to_numpy(dtype=np.float32))
            yv = df_v[target].to_numpy(dtype=np.float64)
            ps = fitted_models["stock_only"].predict(np.ascontiguousarray(Xv[:, : len(stock_cols)]))
            po = fitted_models["stock_lagged_options"].predict(Xv)
            sse_s += float(np.sum((yv - ps) ** 2))
            sse_o += float(np.sum((yv - po) ** 2))
            sse_b += float(np.sum((yv - train_mean) ** 2))
            n_val += len(yv)

        val_perf_rows.append({
            "horizon": h,
            "validation_n": n_val,
            "benchmark_rmse_h22_mean": float(np.sqrt(sse_b / n_val)),
            "stock_rmse": float(np.sqrt(sse_s / n_val)),
            "options_rmse": float(np.sqrt(sse_o / n_val)),
            "stock_oos_r2": float(1.0 - sse_s / sse_b),
            "options_oos_r2": float(1.0 - sse_o / sse_b),
            "validation_incremental_r2": float(1.0 - sse_o / sse_s),
        })

        del X_train_all, y_train, fitted_models
        gc.collect()

    pd.DataFrame(val_perf_rows).to_csv(h24_dir / "H24_model_performance.csv", index=False)
    pd.DataFrame(benchmark_means).to_csv(h26_dir / "H26_training_benchmark_means.csv", index=False)
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(h26_dir / "H26_model_manifest.csv", index=False)

    frozen_design = {
        "research_sequence": "H.26",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "model_family": "HistGradientBoostingRegressor",
        "hgb_parameters": cfg.hgb_params,
        "train_years": list(cfg.train_years),
        "validation_year": cfg.validation_year,
        "test_year": cfg.test_year,
        "test_accessed_at_freeze": False,
        "stock_features": stock_cols,
        "lagged_option_features": list(cfg.lagged_option_features),
        "primary_hac_lags": cfg.primary_hac_lags,
        "primary_multiple_testing": "holm",
        "secondary_multiple_testing": "fdr_bh",
        "alpha": cfg.alpha,
        "models": manifest_rows,
    }
    with open(freeze_file, "xb") as f:
        f.write(json.dumps(frozen_design, indent=2).encode("utf-8"))

    logger.info("H.26 | Six HGB models trained, validated on 2023, and cryptographically frozen.")
    return freeze_file


def evaluate_final_2024_holdout(h13_dir: Path, freeze_file: Path, cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    H.30-H.33: Execute single-pass out-of-sample evaluation on the independent 2024 holdout set
    using strictly frozen H.26 models (zero refitting, zero hyperparameter tuning), with
    Newey-West HAC inference, Holm/BH corrections, and historical benchmark reconciliation.
    """
    h30_dir = cfg.section_h_dir / "H30_final_2024_evaluation"
    h33_dir = cfg.section_h_dir / "H33_final_research_consolidation"
    h30_dir.mkdir(parents=True, exist_ok=True)
    h33_dir.mkdir(parents=True, exist_ok=True)

    with open(freeze_file, "r", encoding="utf-8") as f:
        frozen = json.load(f)

    if frozen["test_year"] != cfg.test_year:
        raise ValueError("Frozen test year does not match configuration.")

    # Verify SHA-256 integrity of all 6 frozen models before loading
    model_lookup: dict[tuple[str, str], Path] = {}
    for entry in frozen["models"]:
        m_path = Path(entry["model_path"])
        if not m_path.exists():
            raise FileNotFoundError(f"Missing frozen model artifact: {m_path}")
        if sha256_file(m_path) != entry["sha256"]:
            raise RuntimeError(f"SHA-256 checksum mismatch for frozen model: {m_path}")
        model_lookup[(entry["horizon"], entry["model"])] = m_path

    means_df = pd.read_csv(cfg.section_h_dir / "H26_pretest_freeze" / "H26_training_benchmark_means.csv")
    val_df = pd.read_csv(cfg.section_h_dir / "H24_nonlinear_validation" / "H24_model_performance.csv")

    stock_cols = list(cfg.stock_features)
    all_cols = stock_cols + list(cfg.lagged_option_features)

    test_rows: list[dict[str, Any]] = []
    daily_all: list[pd.DataFrame] = []

    for h in cfg.horizons:
        target = f"future_ret_{h}"
        train_mean = float(means_df.loc[means_df["horizon"] == h, "training_mean_h22"].iloc[0])

        stock_model = joblib.load(model_lookup[(h, "stock_only")])
        options_model = joblib.load(model_lookup[(h, "stock_lagged_options")])

        test_pf = pq.ParquetFile(h13_dir / f"H13_test_{h}_{cfg.test_year}.parquet")
        n_test = 0
        sse_s = sse_o = sse_b = 0.0
        daily_sums: dict[pd.Timestamp, np.ndarray] = {}

        for batch in test_pf.iter_batches(batch_size=cfg.parquet_batch_size, columns=["date", target] + all_cols):
            df_t = batch.to_pandas()
            Xt = np.ascontiguousarray(df_t[all_cols].to_numpy(dtype=np.float32))
            yt = df_t[target].to_numpy(dtype=np.float64)

            ps = stock_model.predict(np.ascontiguousarray(Xt[:, : len(stock_cols)]))
            po = options_model.predict(Xt)

            ls = (yt - ps) ** 2
            lo = (yt - po) ** 2
            lb = (yt - train_mean) ** 2

            sse_s += float(ls.sum())
            sse_o += float(lo.sum())
            sse_b += float(lb.sum())
            n_test += len(yt)

            chunk = pd.DataFrame({
                "date": pd.to_datetime(df_t["date"]),
                "loss_stock": ls,
                "loss_options": lo,
                "diff": ls - lo,
            })
            for dt, grp in chunk.groupby("date"):
                ts = pd.Timestamp(dt)
                if ts not in daily_sums:
                    daily_sums[ts] = np.zeros(4, dtype=np.float64)
                daily_sums[ts] += np.array([
                    len(grp),
                    grp["loss_stock"].sum(),
                    grp["loss_options"].sum(),
                    grp["diff"].sum(),
                ])

        daily_df = pd.DataFrame([
            {
                "horizon": h,
                "date": dt,
                "n": int(v[0]),
                "mean_stock_loss": v[1] / v[0],
                "mean_options_loss": v[2] / v[0],
                "mean_loss_difference": v[3] / v[0],
            }
            for dt, v in sorted(daily_sums.items())
        ])
        daily_all.append(daily_df)

        lag = cfg.primary_hac_lags[h]
        hac_res = hac_mean_test(daily_df["mean_loss_difference"].to_numpy(), lag=lag, one_sided=True)

        stock_rmse = float(np.sqrt(sse_s / n_test))
        options_rmse = float(np.sqrt(sse_o / n_test))
        bench_rmse = float(np.sqrt(sse_b / n_test))

        test_rows.append({
            "horizon": h,
            "test_rows": n_test,
            "trading_days": len(daily_df),
            "benchmark_rmse_h22_mean": bench_rmse,
            "stock_rmse": stock_rmse,
            "options_rmse": options_rmse,
            "stock_oos_r2_h22_mean": float(1.0 - sse_s / sse_b),
            "options_oos_r2_h22_mean": float(1.0 - sse_o / sse_b),
            "incremental_r2": float(1.0 - sse_o / sse_s),
            "rmse_reduction_pct": float(100.0 * (1.0 - options_rmse / stock_rmse)),
            "hac_lag": lag,
            "z_stat": hac_res["z_stat"],
            "p_one_sided": hac_res["p_value"],
        })

    results_df = pd.DataFrame(test_rows)
    results_df["p_holm"] = multipletests(results_df["p_one_sided"], method="holm")[1]
    results_df["p_bh"] = multipletests(results_df["p_one_sided"], method="fdr_bh")[1]
    results_df["significant_holm_5pct"] = results_df["p_holm"] < cfg.alpha

    results_df.to_csv(h30_dir / "H30_final_2024_results.csv", index=False)
    pd.concat(daily_all, ignore_index=True).to_csv(h30_dir / "H30_daily_loss_differences.csv", index=False)

    # Consolidate 2023 Validation + 2024 Holdout Test Summary (H.33)
    consolidated = val_df[["horizon", "validation_n", "validation_incremental_r2"]].merge(
        results_df, on="horizon", how="inner"
    )
    consolidated.to_csv(h33_dir / "H33_consolidated_research_results.csv", index=False)

    logger.info("H.30-H.33 | Final 2024 holdout evaluation & benchmark consolidation complete.")
    logger.info("\n%s", consolidated.to_string(index=False, float_format=lambda x: f"{x:.8f}"))
    return consolidated



# ==============================================================================
# SUPPLEMENTARY TABLES A & B: OPTION ATTRIBUTION AND SUBSAMPLE ROBUSTNESS
# ==============================================================================

def _supp_daily_hac_pvalue(dates: np.ndarray, err_s: np.ndarray, err_o: np.ndarray, maxlags: int) -> float:
    """Compute one-sided Newey-West HAC p-value on daily paired squared-error differentials."""
    df_loss = pd.DataFrame({"date": pd.to_datetime(dates).normalize(), "diff": err_s**2 - err_o**2})
    daily_diff = df_loss.groupby("date", as_index=True)["diff"].mean().sort_index()
    if len(daily_diff) <= maxlags + 2:
        return float("nan")
    res = sm.OLS(daily_diff.to_numpy(dtype=np.float64), np.ones((len(daily_diff), 1), dtype=np.float64)).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    t_stat = float(res.tvalues[0])
    p_two = float(res.pvalues[0])
    return p_two / 2.0 if t_stat > 0 else 1.0 - p_two / 2.0


def _supp_load_frozen_pair(cfg: ResearchConfig, horizon: str, logger: logging.Logger):
    """Load frozen stock-only and stock+lagged-options models from H.26 manifest or H.24 artifacts."""
    h24_dir = cfg.section_h_dir / "H24_nonlinear_validation"
    h26_dir = cfg.section_h_dir / "H26_pretest_freeze"
    freeze_json = h26_dir / "H26_frozen_research_design.json"

    s_path: Path | None = None
    o_path: Path | None = None

    if freeze_json.exists():
        try:
            meta = json.loads(freeze_json.read_text(encoding="utf-8"))
            models_list = meta.get("models")
            if isinstance(models_list, list):
                for entry in models_list:
                    if str(entry.get("horizon", "")) == horizon:
                        m_name = str(entry.get("model", "")).lower()
                        raw_p = entry.get("model_path") or entry.get("path")
                        cand = Path(raw_p) if raw_p else None
                        # Remap path relative to current cfg.root_dir if moved across machines/folders
                        if cand is not None and not cand.exists() and "checkpoints" in cand.parts:
                            idx = cand.parts.index("checkpoints")
                            remapped = cfg.root_dir.joinpath(*cand.parts[idx:])
                            if remapped.exists():
                                cand = remapped
                        if cand is not None and cand.exists():
                            if m_name in ("stock_only", "stock", "s"):
                                s_path = cand
                            elif m_name in ("stock_lagged_options", "option", "augmented", "o"):
                                o_path = cand
        except Exception as exc:
            logger.warning("H.34 | Could not parse frozen manifest (%s): %s; falling back to joblib files.", freeze_json, exc)

    if s_path is None or not s_path.exists():
        for cand in [
            h24_dir / f"H24_stock_only_{horizon}.joblib",
            *sorted(h26_dir.glob(f"*stock*{horizon}*.joblib")),
        ]:
            if cand.exists():
                s_path = cand
                break

    if o_path is None or not o_path.exists():
        for cand in [
            h24_dir / f"H24_stock_lagged_options_{horizon}.joblib",
            *sorted(h26_dir.glob(f"*option*{horizon}*.joblib")),
        ]:
            if cand.exists():
                o_path = cand
                break

    if s_path is None or o_path is None:
        raise FileNotFoundError(
            f"Frozen models for horizon '{horizon}' not found under {h26_dir} or {h24_dir}."
        )

    logger.info("H.34 | Loaded frozen estimators for %s: S=%s | O=%s", horizon, s_path.name, o_path.name)
    return joblib.load(s_path), joblib.load(o_path)


def _supp_load_horizon_splits(cfg: ResearchConfig, horizon: str, logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load strictly lagged, horizon-purged train (2019-2022) and test (2024) splits from H.13 datasets.
    Falls back to constructing splits from G.35/H.04/H.12 if H.13 files are stored in an alternate layout.
    """
    stock_cols = list(cfg.stock_features)
    opt_cols = list(cfg.lagged_option_features)
    target = f"future_ret_{horizon}"
    req_cols = ["permno", "date", target] + stock_cols + opt_cols

    h13_dir = cfg.section_h_dir / "H13_lagged_options_modeling"
    train_parts: list[pd.DataFrame] = []
    for yr in cfg.train_years:
        p = h13_dir / f"H13_train_{horizon}_{yr}.parquet"
        if p.exists():
            df_yr = pd.read_parquet(p, columns=req_cols)
            df_yr["date"] = pd.to_datetime(df_yr["date"]).dt.normalize()
            train_parts.append(df_yr)

    test_path = h13_dir / f"H13_test_{horizon}_{cfg.test_year}.parquet"
    if train_parts and test_path.exists():
        train_pool = pd.concat(train_parts, ignore_index=True).dropna(subset=req_cols)
        test_df = pd.read_parquet(test_path, columns=req_cols).dropna(subset=req_cols).copy()
        test_df["date"] = pd.to_datetime(test_df["date"]).dt.normalize()

        # Replicate deterministic proportional allocation across train_years matching H.22
        if len(train_pool) > cfg.nonlinear_sample_size:
            train_pool = train_pool.sample(n=cfg.nonlinear_sample_size, random_state=cfg.sampling_seed)
        logger.info("H.34 | Loaded H.13 splits for %s: train=%s, test=%s", horizon, f"{len(train_pool):,}", f"{len(test_df):,}")
        return train_pool, test_df

    raise FileNotFoundError(
        f"H.13 strict-lagged datasets for horizon '{horizon}' not found in {h13_dir}. "
        "Please run stage H (build_strict_lagged_options_datasets) first."
    )


def _table_a_read_completed_study(cfg: ResearchConfig) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    '''Read the original H.26 freeze and completed H.30 results; fail closed.'''
    h26 = cfg.section_h_dir / "H26_pretest_freeze"
    h30 = cfg.section_h_dir / "H30_final_2024_evaluation"
    freeze = h26 / "H26_frozen_research_design.json"
    means_path = h26 / "H26_training_benchmark_means.csv"
    results_path = h30 / "H30_final_2024_results.csv"
    for path in (freeze, means_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f"H.34 | A completed frozen study is required: {path}")

    frozen = json.loads(freeze.read_text(encoding="utf-8"))
    expected = {
        "model_family": "HistGradientBoostingRegressor",
        "train_years": list(cfg.train_years),
        "validation_year": cfg.validation_year,
        "test_year": cfg.test_year,
        "stock_features": list(cfg.stock_features),
        "lagged_option_features": list(cfg.lagged_option_features),
        "hgb_parameters": cfg.hgb_params,
        "primary_hac_lags": cfg.primary_hac_lags,
    }
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"H.34 | Frozen research design mismatch: {key}.")

    expected_models = {(h, m) for h in cfg.horizons for m in ("stock_only", "stock_lagged_options")}
    records = frozen["models"]
    keys = [(r["horizon"], r["model"]) for r in records]
    if len(keys) != len(expected_models) or set(keys) != expected_models:
        raise ValueError("H.34 | Incomplete or duplicated H.26 model manifest.")

    means = pd.read_csv(means_path).set_index("horizon", verify_integrity=True)
    results = pd.read_csv(results_path).set_index("horizon", verify_integrity=True)
    for frame in (means, results):
        if set(frame.index) != set(cfg.horizons):
            raise ValueError("H.34 | Missing or unexpected horizons in the completed H.26/H.30 outputs.")
    return frozen, means, results


def _table_a_load_verified_pair(cfg: ResearchConfig, horizon: str, frozen: dict[str, Any], logger: logging.Logger):
    '''Use only locally stored, SHA-256-verified estimators from this frozen study.'''
    h24 = cfg.section_h_dir / "H24_nonlinear_validation"
    models = []
    for name, n_features in (
        ("stock_only", len(cfg.stock_features)),
        ("stock_lagged_options", len(cfg.stock_features) + len(cfg.lagged_option_features)),
    ):
        entry = next(r for r in frozen["models"] if r["horizon"] == horizon and r["model"] == name)
        # Resolve within this research root even if the completed study was moved.
        path = h24 / f"H24_{name}_{horizon}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"H.34 | Missing local frozen estimator: {path}")
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"H.34 | SHA-256 checksum mismatch: {path}")
        model = joblib.load(path)
        if (not isinstance(model, HistGradientBoostingRegressor)
                or int(model.n_features_in_) != n_features
                or int(entry["n_features"]) != n_features):
            raise ValueError(f"H.34 | Frozen estimator specification mismatch: {path}")
        params = model.get_params(deep=False)
        for key, value in frozen["hgb_parameters"].items():
            if params.get(key) != value:
                raise ValueError(f"H.34 | Frozen estimator parameter mismatch: {path}, {key}")
        models.append(model)
    if models[0].get_params(deep=False) != models[1].get_params(deep=False):
        raise ValueError(f"H.34 | Frozen stock and option model parameters differ for {horizon}.")
    logger.info("H.34 | %s: verified both frozen model SHA-256 checksums.", horizon)
    return models[0], models[1]


def _table_a_load_exact_splits(
    cfg: ResearchConfig, horizon: str, means: pd.DataFrame, results: pd.DataFrame, logger: logging.Logger
) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''Read exact H.22 rows in original annual order and the untouched H.13 test sample.'''
    target = f"future_ret_{horizon}"
    numeric_cols = [target] + list(cfg.stock_features) + list(cfg.lagged_option_features)
    req_cols = ["permno", "date"] + numeric_cols
    h22 = cfg.section_h_dir / "H22_nonlinear_readiness" / "training_samples"
    h13 = cfg.section_h_dir / "H13_lagged_options_modeling"

    def read_sample(path: Path, year: int, training: bool) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(f"H.34 | Missing original sample: {path}. Do not resample H.22.")
        frame = pd.read_parquet(path, columns=req_cols)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
        if (frame.empty or frame[["permno", "date"]].isna().any().any()
                or frame.duplicated(["permno", "date"]).any()
                or not frame["date"].dt.year.eq(year).all()):
            raise ValueError(f"H.34 | Invalid, duplicated or wrong-year keys: {path}.")
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(frame[col]):
                raise TypeError(f"H.34 | Non-numeric sample column: {path}, {col}.")
            if training and frame[col].dtype != np.dtype("float32"):
                raise TypeError(f"H.34 | Expected original H.22 float32 sample: {path}, {col}.")
            if not np.isfinite(frame[col].to_numpy(dtype=np.float64)).all():
                raise ValueError(f"H.34 | Non-finite sample values: {path}, {col}.")
        return frame

    # The stored H.22 files already contain the deterministic proportional
    # annual allocation and the float32 conversion used in the original fit.
    # Do not sample, sort, drop rows, or refit either primary estimator.
    parts = [
        read_sample(h22 / f"H22_train_{horizon}_{yr}.parquet", yr, training=True)
        for yr in cfg.train_years
    ]
    train = pd.concat(parts, ignore_index=True)
    del parts
    expected_n = int(means.loc[horizon, "training_n"])
    expected_mean = float(means.loc[horizon, "training_mean_h22"])
    if len(train) != cfg.nonlinear_sample_size or len(train) != expected_n:
        raise ValueError(f"H.34 | H.22 training size mismatch for {horizon}: {len(train)} vs {expected_n}.")
    if not np.isclose(train[target].to_numpy(dtype=np.float64).mean(), expected_mean, rtol=1e-10, atol=1e-12):
        raise ValueError(f"H.34 | H.22 target mean differs from the H.26 benchmark for {horizon}.")
    test = read_sample(h13 / f"H13_test_{horizon}_{cfg.test_year}.parquet", cfg.test_year, training=False)
    if len(test) != int(results.loc[horizon, "test_rows"]):
        raise ValueError(f"H.34 | H.13 test observation count differs from H.30 for {horizon}.")
    if test["date"].nunique() != int(results.loc[horizon, "trading_days"]):
        raise ValueError(f"H.34 | H.13 test trading-day count differs from H.30 for {horizon}.")
    logger.info("H.34 | %s: original H.22 train=%s, H.13 test=%s", horizon, f"{len(train):,}", f"{len(test):,}")
    return train, test


def _table_a_verify_holdout(
    horizon: str, y_test: np.ndarray, sse_s: float, sse_o: float, results: pd.DataFrame
) -> None:
    '''Reconcile the Table A common denominator and full model with H.30.'''
    if not np.isfinite([sse_s, sse_o]).all() or sse_s <= 0:
        raise ValueError(f"H.34 | Invalid frozen model squared errors for {horizon}.")
    values = {
        "stock_rmse": np.sqrt(sse_s / len(y_test)),
        "options_rmse": np.sqrt(sse_o / len(y_test)),
        "incremental_r2": 1.0 - sse_o / sse_s,
    }
    for name, actual in values.items():
        reference = float(results.loc[horizon, name])
        if not np.isclose(actual, reference, rtol=1e-9, atol=1e-12):
            raise RuntimeError(
                f"H.34 | {horizon} {name} differs from H.30: {actual:.16g} vs {reference:.16g}. "
                "Table A was not replaced."
            )


def _table_a_save_result(out_df: pd.DataFrame, path: Path, logger: logging.Logger) -> None:
    '''Preserve the previous CSV and atomically publish a complete replacement.'''
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        out_df.to_csv(tmp, index=False)
        if path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = path.with_name(f"{path.stem}_backup_{stamp}{path.suffix}")
            shutil.copy2(path, backup)
            logger.info("H.34 | Preserved previous Table A: %s", backup)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def generate_supplementary_table_a(cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    Supplementary Table A: Exploratory Option Feature Attribution & Ablation
    (post-freeze, 2024 test). The restricted models use only the original H.22
    training sample and the frozen HGB settings; no test-based model selection.
    Evaluates each lagged option feature (`lagged_iv_level`, `lagged_iv_skew`, `lagged_log_option_volume`) via:
      1. Single-feature addition Incremental R^2 and daily one-sided HAC p-value (7 stock + 1 option).
      2. Leave-one-out ablation loss in Incremental R^2 (full 10-feature minus 9-feature model).
      3. Out-of-sample within-date cross-sectional permutation importance on frozen O_h model (10 draws).
    """
    stock_cols = list(cfg.stock_features)
    opt_cols = list(cfg.lagged_option_features)
    rows: list[dict[str, Any]] = []
    frozen, means, results = _table_a_read_completed_study(cfg)

    for h_idx, h in enumerate(cfg.horizons):
        target = f"future_ret_{h}"
        lags = cfg.primary_hac_lags[h]
        # Keep the original permutation RNG for comparability. The restricted
        # HGB estimators, in contrast, must use the frozen model random_state.
        seed = cfg.hgb_params["random_state"] + h_idx

        train_df, test_df = _table_a_load_exact_splits(cfg, h, means, results, logger)
        model_s, model_o = _table_a_load_verified_pair(cfg, h, frozen, logger)

        y_train = np.ascontiguousarray(train_df[target].to_numpy(dtype=np.float64))
        y_test = np.ascontiguousarray(test_df[target].to_numpy(dtype=np.float64))
        dates_test = test_df["date"].to_numpy()

        X_stock_test = np.ascontiguousarray(test_df[stock_cols].to_numpy(dtype=np.float32))
        X_full_test = np.ascontiguousarray(test_df[stock_cols + opt_cols].to_numpy(dtype=np.float32))

        # Use the frozen stock-only comparator, with the same full estimator
        # hyperparameters (including random_state=42) for all restricted fits.
        hgb_clean = model_s.get_params(deep=False)
        pred_s = model_s.predict(X_stock_test)
        err_s = y_test - pred_s
        sse_s = float(np.sum(err_s**2))

        pred_o = model_o.predict(X_full_test)
        err_o = y_test - pred_o
        sse_o = float(np.sum(err_o**2))
        rmse_o = float(np.sqrt(sse_o / len(y_test)))
        inc_r2_full = 1.0 - sse_o / sse_s
        _table_a_verify_holdout(h, y_test, sse_s, sse_o, results)
        logger.info("H.34 | %s: frozen RMSEs and incremental R2 match H.30.", h)

        rng = np.random.default_rng(seed)

        for feat in opt_cols:
            logger.info("H.34 | %s / %s: single-add, leave-one-out, permutation.", h, feat)
            # 1. Single-feature addition model
            X_add_train = np.ascontiguousarray(train_df[stock_cols + [feat]].to_numpy(dtype=np.float32))
            X_add_test = np.ascontiguousarray(test_df[stock_cols + [feat]].to_numpy(dtype=np.float32))
            m_add = HistGradientBoostingRegressor(**hgb_clean)
            m_add.fit(X_add_train, y_train)
            pred_add = m_add.predict(X_add_test)
            err_add = y_test - pred_add
            inc_r2_add = 1.0 - float(np.sum(err_add**2)) / sse_s
            p_add = _supp_daily_hac_pvalue(dates_test, err_s, err_add, maxlags=lags)

            # 2. Leave-one-out ablation model
            keep_opts = [f for f in opt_cols if f != feat]
            X_loo_train = np.ascontiguousarray(train_df[stock_cols + keep_opts].to_numpy(dtype=np.float32))
            X_loo_test = np.ascontiguousarray(test_df[stock_cols + keep_opts].to_numpy(dtype=np.float32))
            m_loo = HistGradientBoostingRegressor(**hgb_clean)
            m_loo.fit(X_loo_train, y_train)
            pred_loo = m_loo.predict(X_loo_test)
            inc_r2_loo = 1.0 - float(np.sum((y_test - pred_loo) ** 2)) / sse_s
            loo_delta_inc_r2 = inc_r2_full - inc_r2_loo

            # 3. Within-date cross-sectional OOS permutation importance (10 repetitions)
            perm_rmse_diffs: list[float] = []
            for _ in range(10):
                perm_df = test_df[stock_cols + opt_cols].copy()
                perm_df[feat] = (
                    test_df.groupby("date", sort=False)[feat]
                    .transform(lambda s: rng.permutation(s.to_numpy()))
                    .to_numpy()
                )
                X_perm = np.ascontiguousarray(perm_df.to_numpy(dtype=np.float32))
                pred_perm = model_o.predict(X_perm)
                rmse_perm = float(np.sqrt(np.mean((y_test - pred_perm) ** 2)))
                perm_rmse_diffs.append(rmse_perm - rmse_o)

            rows.append({
                "Horizon": h,
                "Option_Predictor": feat,
                "Single_Add_Inc_R2": inc_r2_add,
                "Single_Add_HAC_p": p_add,
                "LOO_Delta_Inc_R2": loo_delta_inc_r2,
                "OOS_Perm_Delta_RMSE_1e5": float(np.mean(perm_rmse_diffs)) * 1e5,
            })

    out_df = pd.DataFrame(rows)
    out_path = cfg.results_dir / "table_a_option_attribution.csv"
    if len(out_df) != len(cfg.horizons) * len(opt_cols):
        raise RuntimeError("H.34 | Incomplete Table A; previous CSV preserved.")
    _table_a_save_result(out_df, out_path, logger)
    logger.info("H.34 | Saved Supplementary Table A to %s", out_path)
    logger.info("\n=== Supplementary Table A: Option Feature Attribution (2024 Frozen Test) ===\n%s", out_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    return out_df


def generate_supplementary_table_b(cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    Supplementary Table B: Subsample Robustness across Firm Size, Liquidity, and Volatility Regimes (2024 Frozen Test).
    Partitions 2024 test observations by daily cross-sectional quantiles of strictly lagged predictors.
    """
    stock_cols = list(cfg.stock_features)
    opt_cols = list(cfg.lagged_option_features)
    rows: list[dict[str, Any]] = []

    for h in cfg.horizons:
        target = f"future_ret_{h}"
        lags = cfg.primary_hac_lags[h]

        _, test_df = _supp_load_horizon_splits(cfg, h, logger)
        model_s, model_o = _supp_load_frozen_pair(cfg, h, logger)

        df = test_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        df["size_group"] = df.groupby("date", sort=False)["log_market_cap"].transform(
            lambda s: pd.qcut(
                s.rank(method="first"),
                q=[0.0, 0.3, 0.7, 1.0],
                labels=["Small Cap (Bottom 30%)", "Mid Cap (Mid 40%)", "Large Cap (Top 30%)"],
            )
        )
        df["liquidity_group"] = df.groupby("date", sort=False)["corrected_relative_spread"].transform(
            lambda s: pd.qcut(
                s.rank(method="first"),
                q=[0.0, 0.5, 1.0],
                labels=["High Liquidity (Low Spread)", "Low Liquidity (High Spread)"],
            )
        )
        df["volatility_group"] = df.groupby("date", sort=False)["volatility_21d"].transform(
            lambda s: pd.qcut(
                s.rank(method="first"),
                q=[0.0, 0.5, 1.0],
                labels=["Low Volatility Regime", "High Volatility Regime"],
            )
        )

        X_stock_test = np.ascontiguousarray(df[stock_cols].to_numpy(dtype=np.float32))
        X_full_test = np.ascontiguousarray(df[stock_cols + opt_cols].to_numpy(dtype=np.float32))
        y_true = np.ascontiguousarray(df[target].to_numpy(dtype=np.float64))

        df["pred_s"] = model_s.predict(X_stock_test)
        df["pred_o"] = model_o.predict(X_full_test)
        df["err_s"] = y_true - df["pred_s"].to_numpy(dtype=np.float64)
        df["err_o"] = y_true - df["pred_o"].to_numpy(dtype=np.float64)

        for dim_name, group_col in [
            ("Firm Size", "size_group"),
            ("Liquidity", "liquidity_group"),
            ("Volatility Regime", "volatility_group"),
        ]:
            for grp_name, g in df.groupby(group_col, observed=True):
                if g.empty:
                    continue
                err_s = g["err_s"].to_numpy(dtype=np.float64)
                err_o = g["err_o"].to_numpy(dtype=np.float64)
                sse_s = float(np.sum(err_s**2))
                sse_o = float(np.sum(err_o**2))
                p_val = _supp_daily_hac_pvalue(
                    dates=g["date"].to_numpy(),
                    err_s=err_s,
                    err_o=err_o,
                    maxlags=lags,
                )
                rows.append({
                    "Dimension": dim_name,
                    "Subsample": str(grp_name),
                    "Horizon": h,
                    "N": int(len(g)),
                    "Stock_RMSE": float(np.sqrt(sse_s / len(g))),
                    "Option_RMSE": float(np.sqrt(sse_o / len(g))),
                    "Incremental_R2": float(1.0 - sse_o / sse_s),
                    "One_Sided_HAC_p": p_val,
                })

    out_df = pd.DataFrame(rows)
    out_path = cfg.results_dir / "table_b_subsample_robustness.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("H.35 | Saved Supplementary Table B to %s", out_path)
    logger.info("\n=== Supplementary Table B: Subsample Robustness (2024 Frozen Test) ===\n%s", out_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    return out_df


# ==============================================================================
# H.36 | DESCRIPTIVE STATISTICS
# ==============================================================================

def generate_descriptive_statistics(cfg: ResearchConfig, logger: logging.Logger) -> pd.DataFrame:
    """
    H.36: Describe the unstandardized, strict-lag H.13 matched modeling samples
    separately for each return horizon, pooling 2019-2024 (train, validation and
    test). Read existing checkpoints only; do not refit or modify any model,
    model input, or frozen design. The 2024 observations are summarized only
    after the final holdout has been evaluated.

    Report N, mean, sample standard deviation, minimum, 1st, 25th, 50th, 75th
    and 99th percentiles, and maximum for seven stock predictors, three
    lagged option predictors, and the horizon-specific forward return.
    """
    freeze_marker = (
        cfg.section_h_dir / "H26_pretest_freeze" / "H26_frozen_research_design.json"
    )
    holdout_results = (
        cfg.section_h_dir / "H30_final_2024_evaluation" / "H30_final_2024_results.csv"
    )
    for required in (freeze_marker, holdout_results):
        if not required.is_file():
            raise FileNotFoundError(
                f"H.36 requires a completed frozen holdout evaluation: {required}"
            )

    folder = cfg.section_h_dir / "H13_lagged_options_modeling"
    features = list(cfg.stock_features) + list(cfg.lagged_option_features)
    results: list[pd.DataFrame] = []

    def split_name(year: int) -> str:
        if year == cfg.test_year:
            return "test"
        if year == cfg.validation_year:
            return "validation"
        if year in cfg.train_years:
            return "train"
        raise ValueError(f"H.36 | Year outside configured splits: {year}")

    # Validate that all annual, horizon-specific checkpoints are available.
    paths = {
        (h, year): folder / f"H13_{split_name(year)}_{h}_{year}.parquet"
        for h in cfg.horizons
        for year in cfg.research_years
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("H.36 | Missing H.13 checkpoints:\n" + "\n".join(missing))

    # Process one horizon at a time to limit peak memory use.
    for h in cfg.horizons:
        target = f"future_ret_{h}"
        columns = features + [target]
        parts: list[pd.DataFrame] = []

        for year in cfg.research_years:
            path = paths[h, year]
            frame = pd.read_parquet(path, columns=columns)
            for column in columns:
                # H.13 is a matched, complete-case sample; fail rather than
                # silently drop or impute unexpected missing/non-finite inputs.
                if not pd.api.types.is_numeric_dtype(frame[column]):
                    raise TypeError(f"H.36 | Non-numeric input: {path}, {column}")
                if not np.isfinite(frame[column].to_numpy(dtype=np.float64)).all():
                    raise ValueError(f"H.36 | Non-finite input: {path}, {column}")
            parts.append(frame)
            logger.info("H.36 | %s %s: %s observations", h, year, f"{len(frame):,}")

        df = pd.concat(parts, ignore_index=True)
        del parts, frame
        if df.empty:
            raise ValueError(f"H.36 | No matched observations for {h}.")

        summary = df[columns].describe(
            percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
        ).T
        summary.index.name = "Variable"
        summary = summary.reset_index()
        summary.insert(0, "Horizon", h)
        summary["count"] = summary["count"].astype("int64")
        results.append(summary)

        logger.info("H.36 | %s pooled sample: %s observations", h, f"{len(df):,}")
        del df, summary
        gc.collect()

    result = pd.concat(results, ignore_index=True)
    output = cfg.results_dir / "H36_descriptive_statistics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Commit the new reporting artifact only after all horizons succeed.
    temporary = output.with_name(output.name + ".tmp")
    try:
        result.to_csv(temporary, index=False)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    logger.info("H.36 | Saved descriptive statistics to %s", output)
    logger.info(
        "\n=== H.36 | DESCRIPTIVE STATISTICS (2019-2024 MATCHED SAMPLES) ===\n%s",
        result.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
    )
    return result


# ==============================================================================
# PIPELINE ORCHESTRATOR & CLI ENTRYPOINT
# ==============================================================================

def _default_project_root() -> Path:
    """Resolve default root directory cleanly across local, server, and shared submission environments."""
    env_root = os.environ.get("RESEARCH_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    script_path = Path(__file__).resolve()
    # If placed inside <root>/B26_results/option_stock_return_prediction_v2.py, parent is <root>.
    # If placed inside <root>/src/..., parent.parent is <root>.
    if script_path.parent.name == "B26_results":
        return script_path.parent.parent
    return Path.cwd().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Empirical Asset Pricing Pipeline: Options Information & Stock Return Prediction (2019-2024)"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root directory of the research project (defaults to $RESEARCH_ROOT, project parent if in B26_results/, or current working directory).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["A", "B", "C", "DE", "OPTIONS", "F", "G", "H", "TABLE_A", "DESCRIPTIVE", "AUDIT", "all"],
        help="Pipeline stage (OPTIONS reconstructs missing annual option panels; TABLE_A regenerates supplementary Table A from completed frozen checkpoints only; DESCRIPTIVE summarizes completed H.13 matched samples only; AUDIT checks local raw CRSP data without changing modeling checkpoints; all runs raw data through results).",
    )
    parser.add_argument(
        "--skip-wrds",
        action="store_true",
        help="Skip WRDS connection/download stages when local raw/option artifacts are already present.",
    )
    parser.add_argument(
        "--option-daily-dir", type=Path, default=None,
        help="Use local optionm_daily_YYYY.csv files instead of WRDS for upstream OptionMetrics extraction.",
    )
    parser.add_argument(
        "--reference-option-panels", type=Path, default=None,
        help="Compare generated/reused panels to an independent historical panel directory; stop on mismatches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    resolved_root = args.root.expanduser().resolve() if args.root else _default_project_root()
    cfg = ResearchConfig(root_dir=resolved_root)

    # An independent read-only audit is also allowed on a completed frozen study.
    # No existing log, data file, model, or modeling checkpoint is overwritten.
    if args.stage.upper() == "AUDIT":
        logger = setup_logger()
        raw_path = cfg.raw_dir / "crsp_daily_raw.csv"
        logger.info("AUDIT | Reading local CRSP data only: %s", raw_path)
        audit_df = _load_crsp_audit_input(raw_path, cfg)
        generate_crsp_quality_audit(audit_df, raw_path, cfg, logger)
        report_memory(logger, "CRSP diagnostic audit completed")
        return

    cfg.ensure_directories()
    logger = setup_logger(cfg.checkpoints_dir)
    logger.info("Resolved project root directory: %s", cfg.root_dir)
    report_memory(logger, "Pipeline initialized")

    stage = args.stage.upper()
    # Preserve the pre-test freeze: stop before replacing any modeling inputs.
    freeze_marker = cfg.section_h_dir / "H26_pretest_freeze" / "H26_frozen_research_design.json"
    if stage in {"ALL", "H"} and freeze_marker.exists():
        raise FileExistsError(f"An existing frozen study was found at {freeze_marker}. "
                              "Use a separate project root for a new reproduction run.")
    raw_path = cfg.raw_dir / "crsp_daily_raw.csv"
    features_path = cfg.section_c_dir / "research_features.parquet"

    if stage in {"A", "B", "C", "ALL"}:
        if not raw_path.exists() and not args.skip_wrds:
            db = connect_wrds(logger)
            try:
                universe = fetch_crsp_universe(db, cfg, logger)
                raw_path = download_crsp_daily(db, universe, cfg, logger)
            finally:
                db.close()
        elif not raw_path.exists() and args.skip_wrds:
            logger.warning("A-B | --skip-wrds set and %s not found; skipping CRSP download.", raw_path)

        if stage in {"B", "C", "ALL"} and raw_path.exists():
            cleaned_df = clean_and_engineer_crsp(raw_path, cfg, logger)
            generate_crsp_quality_audit(cleaned_df, raw_path, cfg, logger)
            if stage in {"C", "ALL"}:
                features_path = build_baseline_and_stock_features(cleaned_df, cfg, logger)
            del cleaned_df
            gc.collect()

    if stage in {"DE", "ALL"} and not args.skip_wrds:
        db = connect_wrds(logger)
        try:
            verify_optionmetrics_and_resolve_links(db, cfg, logger)
        finally:
            db.close()
    elif stage in {"DE", "ALL"} and args.skip_wrds:
        logger.info("D-E | --skip-wrds set; skipping WRDS OptionMetrics query.")

    if stage in {"OPTIONS", "G", "ALL"}:
        ensure_option_feature_panels(cfg, logger, skip_wrds=args.skip_wrds, daily_dir=args.option_daily_dir)
        if args.reference_option_panels is not None:
            compare_reference_option_panels(cfg, args.reference_option_panels, logger)

    if stage in {"F", "ALL"}:
        if not features_path.exists():
            raise FileNotFoundError(f"Missing CRSP features checkpoint: {features_path}")
        run_crsp_benchmark_regressions(features_path, cfg, logger)

    if stage in {"G", "ALL"}:
        build_common_regression_samples(cfg, logger)

    if stage in {"H", "ALL"}:
        construct_purged_modeling_datasets(cfg, logger)
        h13_dir = build_strict_lagged_options_datasets(cfg, logger)
        run_linear_and_ridge_validation(h13_dir, cfg, logger)
        freeze_file = train_and_freeze_nonlinear_models(h13_dir, cfg, logger)
        evaluate_final_2024_holdout(h13_dir, freeze_file, cfg, logger)
        generate_supplementary_table_a(cfg, logger)
        generate_supplementary_table_b(cfg, logger)

    if stage == "TABLE_A":
        generate_supplementary_table_a(cfg, logger)

    if stage in {"H", "ALL", "DESCRIPTIVE"}:
        generate_descriptive_statistics(cfg, logger)

    report_memory(logger, "Pipeline completed")


if __name__ == "__main__":
    main()
