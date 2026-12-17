"""Focused, leak-free dataset loader for Hybrid Anomaly Detection Benchmark.

Prepares 3 real/benchmark datasets with causal behavioral sliding-window features,
Train-only frequency encoding, and native Categorical Embedding indices for TabNet:
1. ieee_cis        : IEEE-CIS Fraud Detection (590,540 real online payment transactions)
2. neurips_baf     : NeurIPS 2022 Bank Account Fraud - Base.csv (1,000,000 banking records)
3. ulb_creditcard  : ULB European Credit Card Fraud (284,807 real card transactions)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


@dataclass
class PreparedDataset:
    dataset_key: str
    dataset_title: str
    feature_names: list[str]      # [num_cols ..., cat_cols ...]
    num_count: int                # First num_count columns are continuous float32
    cat_idxs: list[int]           # Indices of categorical columns for TabNet embeddings
    cat_dims: list[int]           # Cardinalities of categorical columns (fitted on Train only)
    behav_indices: list[int]      # Subset of continuous indices [0..num_count-1] for Tier-1 IF
    X_tab: np.ndarray             # float32 (N, D): scaled numeric + integer categorical IDs
    X_raw_tree: np.ndarray        # float32 (N, D): unscaled imputed numeric + integer cat IDs (for RF)
    y_all: np.ndarray             # int32 (N,)
    train_end: int                # 0 : train_end -> Train (59.5%)
    val_end: int                  # train_end : val_end -> Temporal Validation (10.5%); val_end : N -> Test (30%)
    rule_pred_test: np.ndarray    # int32 (N_test,)


def scan_kaggle_inputs(root_dir: str = "/kaggle/input") -> dict[str, str]:
    found: dict[str, str] = {}
    if not os.path.exists(root_dir):
        return found
    for dirname, _, filenames in os.walk(root_dir):
        for fname in filenames:
            found[fname] = os.path.join(dirname, fname)
    return found


def reduce_mem_usage(df: pd.DataFrame, keep_full_precision: set[str] | None = None) -> pd.DataFrame:
    keep = keep_full_precision or set()
    for col in df.columns:
        if col in keep:
            continue
        col_type = df[col].dtype
        if col_type != object and str(col_type) != "category":
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type).startswith(("int", "uint")):
                if c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.float32)
    return df


def add_causal_entity_features(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    amt_col: str,
    device_col: str | None = None,
    time_unit_seconds: float = 1.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute 100% causal (past-only) behavioral features per entity in O(N) vectorized Pandas."""
    ent_codes, _ = pd.factorize(df[entity_col], sort=False)
    ent_series = pd.Series(ent_codes, index=df.index)

    # 1. Cumulative transaction count up to t
    cum_tx = (df.groupby(ent_series).cumcount() + 1).astype(np.float32)
    df["uid_tx_count"] = cum_tx

    # 2. Inter-arrival time & 3-transaction burst velocity
    time_vals = df[time_col].astype(np.float64)
    prev_time = time_vals.groupby(ent_series).shift(1)
    tx_diff_sec = ((time_vals - prev_time) * time_unit_seconds).fillna(999999.0).clip(lower=0.0)
    df["tx_time_diff"] = tx_diff_sec.astype(np.float32)

    time_3 = time_vals.groupby(ent_series).shift(3)
    span_3_hr = (((time_vals - time_3) * time_unit_seconds) / 3600.0).fillna(9999.0).clip(lower=0.0)
    df["uid_velocity_3tx"] = np.where(cum_tx >= 4, 3.0 / (span_3_hr + 1e-3), 0.0).clip(0.0, 5000.0).astype(np.float32)

    # 3. Strictly-prior amount baseline (prevents current spike from polluting its own mean/std)
    amt_vals = df[amt_col].astype(np.float64).clip(lower=0.0)
    prior_cnt = cum_tx.astype(np.float64) - 1.0
    prior_sum = amt_vals.groupby(ent_series).cumsum() - amt_vals
    fallback_median = float(amt_vals.iloc[: max(100, int(len(df) * 0.5))].median())
    prior_mean = np.where(prior_cnt > 0, prior_sum / np.maximum(prior_cnt, 1.0), fallback_median)

    df["amt_ratio_mean"] = (amt_vals / (prior_mean + 1.0)).clip(0.0, 500.0).astype(np.float32)
    prev_amt = amt_vals.groupby(ent_series).shift(1).fillna(fallback_median)
    df["amt_change_ratio"] = (amt_vals / (prev_amt + 1.0)).clip(0.0, 500.0).astype(np.float32)

    amt_sq = amt_vals * amt_vals
    prior_sum_sq = amt_sq.groupby(ent_series).cumsum() - amt_sq
    prior_var = np.where(
        prior_cnt > 1,
        np.maximum(0.0, (prior_sum_sq / np.maximum(prior_cnt, 1.0)) - (prior_mean * prior_mean)),
        0.0,
    )
    df["uid_amt_std"] = np.sqrt(prior_var).astype(np.float32)

    behav_cols = [
        amt_col,
        "uid_tx_count",
        "tx_time_diff",
        "uid_velocity_3tx",
        "amt_ratio_mean",
        "amt_change_ratio",
        "uid_amt_std",
    ]

    # 4. Device / environment switch tracking (ATO signal)
    if device_col and device_col in df.columns:
        dev_codes, _ = pd.factorize(df[device_col].fillna("missing").astype(str), sort=False)
        dev_s = pd.Series(dev_codes, index=df.index)
        prev_dev = dev_s.groupby(ent_series).shift(1)
        dev_changed = ((prev_dev.notna()) & (dev_s != prev_dev)).astype(np.float32)
        df["uid_device_changed"] = dev_changed
        df["uid_cum_device_switches"] = (dev_changed.groupby(ent_series).cumsum() + 1.0).astype(np.float32)
        behav_cols.extend(["uid_device_changed", "uid_cum_device_switches"])

    return df, behav_cols


def finalize_splits_and_scaling(
    X_df: pd.DataFrame,
    y: np.ndarray,
    explicit_cat_cols: list[str],
    freq_enc_cols: list[str],
    behav_cols: list[str],
    rule_pred_fn: Any,
    dataset_key: str,
    dataset_title: str,
) -> PreparedDataset:
    n_total = len(X_df)
    val_end = int(n_total * 0.70)          # First 70%: Train + Val; Last 30%: Test
    train_end = int(val_end * 0.85)        # First 59.5%: Train; Next 10.5%: Temporal Val

    rule_pred_test = rule_pred_fn(X_df.iloc[val_end:]).astype(np.int32)

    # 1. Leak-free Train-only log-frequency encoding for high-cardinality entity/device fields
    for fc in freq_enc_cols:
        if fc in X_df.columns:
            s_tr = X_df.iloc[:train_end][fc].fillna("missing").astype(str)
            vc = s_tr.value_counts()
            s_all = X_df[fc].fillna("missing").astype(str)
            X_df[f"{fc}_logfreq"] = np.log1p(s_all.map(vc).fillna(0.0).values).astype(np.float32)

    auto_obj_cols = [c for c in X_df.columns if X_df[c].dtype == object or str(X_df[c].dtype) == "category"]
    cat_cols = list(dict.fromkeys([c for c in explicit_cat_cols if c in X_df.columns] + auto_obj_cols))
    num_cols = [c for c in X_df.columns if c not in cat_cols]

    # Numeric block [0 .. num_count - 1]
    num_mat = np.empty((n_total, len(num_cols)), dtype=np.float32)
    for j, c in enumerate(num_cols):
        num_mat[:, j] = pd.to_numeric(X_df[c], errors="coerce").values.astype(np.float32)
    num_mat[~np.isfinite(num_mat)] = np.nan

    imputer = SimpleImputer(strategy="median")
    imputer.fit(num_mat[:train_end])
    num_raw = imputer.transform(num_mat).astype(np.float32)
    del num_mat

    scaler = RobustScaler()
    scaler.fit(num_raw[:train_end])
    num_scaled = np.clip(scaler.transform(num_raw), -12.0, 12.0).astype(np.float32)

    # Categorical block [num_count .. num_count + len(cat_cols) - 1] mapped strictly on Train
    # Index 0 is reserved for unseen / rare (< 5 occurrences in Train) categories -> crash-proof embeddings
    cat_dims: list[int] = []
    cat_mat = np.zeros((n_total, len(cat_cols)), dtype=np.float32)
    for j, c in enumerate(cat_cols):
        s_tr = X_df.iloc[:train_end][c].fillna("missing").astype(str)
        vc = s_tr.value_counts()
        kept_cats = vc[vc >= 5].index.tolist()
        if len(kept_cats) > 4000:
            kept_cats = kept_cats[:4000]
        mapping = {k: float(idx + 1) for idx, k in enumerate(kept_cats)}
        s_all = X_df[c].fillna("missing").astype(str)
        mapped = s_all.map(mapping).fillna(0.0).values.astype(np.float32)
        dim_c = len(kept_cats) + 1
        cat_mat[:, j] = np.clip(mapped, 0.0, float(dim_c - 1))
        cat_dims.append(dim_c)

    del X_df
    feature_names = num_cols + cat_cols
    num_count = len(num_cols)
    cat_idxs = list(range(num_count, num_count + len(cat_cols)))

    X_tab = np.hstack([num_scaled, cat_mat]).astype(np.float32) if len(cat_cols) > 0 else num_scaled
    X_raw_tree = np.hstack([num_raw, cat_mat]).astype(np.float32) if len(cat_cols) > 0 else num_raw

    behav_indices = [num_cols.index(c) for c in behav_cols if c in num_cols]
    if len(behav_indices) < 4:
        behav_indices = list(range(min(12, num_count)))

    return PreparedDataset(
        dataset_key=dataset_key,
        dataset_title=dataset_title,
        feature_names=feature_names,
        num_count=num_count,
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        behav_indices=behav_indices,
        X_tab=X_tab,
        X_raw_tree=X_raw_tree,
        y_all=y.astype(np.int32),
        train_end=train_end,
        val_end=val_end,
        rule_pred_test=rule_pred_test,
    )


def load_dataset(dataset_key: str, input_root: str = "/kaggle/input") -> PreparedDataset:
    files = scan_kaggle_inputs(input_root)

    if dataset_key == "ieee_cis":
        tx_df = pd.read_csv(files["train_transaction.csv"])
        id_df = pd.read_csv(files["train_identity.csv"])
        df = pd.merge(tx_df, id_df, on="TransactionID", how="left")
        del tx_df, id_df
        df = reduce_mem_usage(df, keep_full_precision={"TransactionID", "TransactionDT"})
        df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

        df["UID"] = df["card1"].fillna(-1).astype(str) + "_" + df["addr1"].fillna(-1).astype(str)
        df["tx_hour"] = ((df["TransactionDT"] // 3600) % 24).astype(np.float32)
        df["log_amt"] = np.log1p(df["TransactionAmt"].clip(lower=0)).astype(np.float32)
        df, behav_cols = add_causal_entity_features(
            df,
            entity_col="UID",
            time_col="TransactionDT",
            amt_col="TransactionAmt",
            device_col="DeviceInfo",
            time_unit_seconds=1.0,
        )

        v_cols = [
            "V12", "V13", "V29", "V30", "V45", "V53", "V54", "V69", "V70", "V75", "V76",
            "V95", "V96", "V97", "V126", "V127", "V128", "V257", "V258", "V283", "V294", "V307", "V308",
        ]
        m_cols = [f"M{i}" for i in range(1, 10)]
        base_cols = [
            "TransactionAmt", "log_amt", "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
            "addr1", "addr2", "dist1", "P_emaildomain", "R_emaildomain",
            "C1", "C2", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
            "D1", "D2", "D3", "D4", "D10", "D15",
            "id_01", "id_02", "id_05", "id_06", "id_11", "id_12", "id_15", "id_17", "id_19", "id_20",
            "id_30", "id_31", "DeviceType", "DeviceInfo", "tx_hour",
        ]
        candidate_cols = list(dict.fromkeys(base_cols + behav_cols + m_cols + v_cols))
        use_cols = [c for c in candidate_cols if c in df.columns]
        explicit_cats = [
            "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
            "addr1", "addr2", "P_emaildomain", "R_emaildomain",
            "id_12", "id_15", "id_30", "id_31", "DeviceType", "DeviceInfo",
        ] + m_cols
        freq_cols = ["card1", "addr1", "P_emaildomain", "DeviceInfo", "id_31"]
        behav_ext = list(dict.fromkeys(behav_cols + [c for c in ["log_amt", "C1", "C2", "C13", "C14", "D1", "D15"] if c in use_cols]))

        y = df["isFraud"].values.astype(np.int32)
        X_df = df[use_cols].copy()
        del df

        def ieee_rule(x_te: pd.DataFrame) -> np.ndarray:
            return (
                ((x_te["tx_time_diff"] < 30) & (x_te["uid_tx_count"] > 10))
                | (x_te["uid_cum_device_switches"] > 2)
                | ((x_te["TransactionAmt"] > 1000) & (x_te["amt_ratio_mean"] > 4.0))
            ).values

        return finalize_splits_and_scaling(
            X_df, y, explicit_cats, freq_cols, behav_ext, ieee_rule,
            "ieee_cis", "IEEE-CIS Fraud Detection (590,540 Real Online Payments)",
        )

    if dataset_key == "neurips_baf":
        df = pd.read_csv(files["Base.csv"])
        df = reduce_mem_usage(df, keep_full_precision={"month"})
        df = df.sort_values("month", kind="mergesort").reset_index(drop=True)

        df["_entity_cohort"] = (
            df["device_os"].astype(str)
            + "_" + df["payment_type"].astype(str)
            + "_" + df["housing_status"].astype(str)
            + "_" + (df["zip_count_4w"] // 250).astype(str)
        )
        df["_pseudo_time"] = np.arange(len(df), dtype=np.int64)
        df["vel_ratio_6h_24h"] = ((df["velocity_6h"].clip(lower=0) + 1.0) / (df["velocity_24h"].clip(lower=0) + 1.0)).astype(np.float32)
        df["vel_ratio_24h_4w"] = ((df["velocity_24h"].clip(lower=0) + 1.0) / (df["velocity_4w"].clip(lower=0) + 1.0)).astype(np.float32)

        df, behav_cols = add_causal_entity_features(
            df,
            entity_col="_entity_cohort",
            time_col="_pseudo_time",
            amt_col="proposed_credit_limit",
            device_col="source",
            time_unit_seconds=60.0,
        )
        y = df["fraud_bool"].values.astype(np.int32)
        drop_cols = {"fraud_bool", "_entity_cohort", "_pseudo_time", "month", "device_fraud_count"}
        use_cols = [c for c in df.columns if c not in drop_cols]
        explicit_cats = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
        freq_cols = ["device_os", "housing_status"]
        behav_ext = list(
            dict.fromkeys(
                [
                    c for c in [
                        "velocity_6h", "velocity_24h", "velocity_4w", "vel_ratio_6h_24h",
                        "vel_ratio_24h_4w", "session_length_in_minutes", "device_distinct_emails_8w",
                        "proposed_credit_limit", "credit_risk_score", "foreign_request",
                    ]
                    if c in use_cols
                ]
                + behav_cols
            )
        )
        X_df = df[use_cols].copy()
        del df

        def baf_rule(x_te: pd.DataFrame) -> np.ndarray:
            return (
                (x_te["device_distinct_emails_8w"] >= 2)
                | ((x_te["proposed_credit_limit"] >= 1500) & (x_te["foreign_request"] >= 1))
                | (x_te["vel_ratio_6h_24h"] > 2.5)
            ).values

        return finalize_splits_and_scaling(
            X_df, y, explicit_cats, freq_cols, behav_ext, baf_rule,
            "neurips_baf", "NeurIPS 2022 Bank Account Fraud (1,000,000 Records, Temporal Months)",
        )

    if dataset_key == "ulb_creditcard":
        df = pd.read_csv(files["creditcard.csv"])
        df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

        df["tx_time_diff"] = df["Time"].diff().fillna(0.0).clip(lower=0.0).astype(np.float32)
        df["tx_hour"] = ((df["Time"] // 3600) % 24).astype(np.float32)
        df["log_amt"] = np.log1p(df["Amount"].clip(lower=0)).astype(np.float32)
        prior_roll_mean = df["Amount"].shift(1).rolling(window=50, min_periods=1).mean().fillna(df["Amount"].median())
        prior_roll_std = df["Amount"].shift(1).rolling(window=50, min_periods=2).std().fillna(1.0)
        df["amt_ratio_mean"] = (df["Amount"] / (prior_roll_mean + 1.0)).clip(0.0, 500.0).astype(np.float32)
        df["uid_amt_std"] = prior_roll_std.astype(np.float32)
        df["rolling_tx_freq"] = (50.0 / (df["Time"].diff(50).fillna(50.0).clip(lower=0.0) + 1.0)).astype(np.float32)

        y = df["Class"].values.astype(np.int32)
        use_cols = [c for c in df.columns if c not in {"Class", "Time"}]
        behav_ext = [
            c for c in [
                "Amount", "log_amt", "tx_time_diff", "amt_ratio_mean", "uid_amt_std", "rolling_tx_freq",
                "V1", "V2", "V3", "V4", "V10", "V11", "V12", "V14", "V16", "V17",
            ]
            if c in use_cols
        ]
        X_df = df[use_cols].copy()
        del df

        def ulb_rule(x_te: pd.DataFrame) -> np.ndarray:
            return (
                ((x_te["Amount"] > 800) & (x_te["amt_ratio_mean"] > 5.0))
                | (x_te["V14"] < -4.0)
                | (x_te["V17"] < -4.0)
            ).values

        return finalize_splits_and_scaling(
            X_df, y, [], [], behav_ext, ulb_rule,
            "ulb_creditcard", "ULB European Credit Card Fraud (284,807 Real Tx, 0.172% Fraud)",
        )

    raise ValueError(f"Unsupported dataset_key: {dataset_key}")
