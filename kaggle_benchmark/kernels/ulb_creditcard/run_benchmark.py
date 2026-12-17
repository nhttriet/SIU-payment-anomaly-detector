from __future__ import annotations

# ==================== MODULE 1: DATA LOADER ====================
"""Focused, leak-free dataset loader for Hybrid Anomaly Detection Benchmark.

Prepares 3 real/benchmark datasets with causal behavioral sliding-window features,
Train-only frequency encoding, and native Categorical Embedding indices for TabNet:
1. ieee_cis        : IEEE-CIS Fraud Detection (590,540 real online payment transactions)
2. neurips_baf     : NeurIPS 2022 Bank Account Fraud - Base.csv (1,000,000 banking records)
3. ulb_creditcard  : ULB European Credit Card Fraud (284,807 real card transactions)
"""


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

# ==================== MODULE 2: BENCHMARK ENGINE ====================
"""Focused Benchmark Engine: Rule-Based vs 1-Tier (RF, TabNet) vs 2-Tier Hybrid (IF/AE + TabNet).

Evaluates 7 concise configurations per dataset under Zero-Leakage Temporal Split:
1. 01. Rule-Based (Quy tắc cứng - Baseline)
2. 02. Isolation Forest (Tầng 1 độc lập - Ablation)
3. 03. Bottleneck Autoencoder (Tầng 1 độc lập GPU - Ablation)
4. 04. Random Forest (Mô hình 1 tầng - Học máy truyền thống)
5. 05. TabNet (Mô hình 1 tầng - Học sâu chú ý bảng trên 100% lưu lượng)
6. 06. Mô hình Lai 2 Tầng: IF + TabNet (Lọc hành vi IF + TabNet chuyên biệt vùng rủi ro)
7. 07. Mô hình Lai 2 Tầng: AE + TabNet (Đề xuất Full-GPU: Lọc & Biểu diễn tiềm ẩn AE + TabNet)
"""


import gc
import json
import os
import subprocess
import sys
import time
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")


def ensure_tabnet() -> Any:
    try:
        from pytorch_tabnet.tab_model import TabNetClassifier
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pytorch-tabnet"])
        from pytorch_tabnet.tab_model import TabNetClassifier
    return TabNetClassifier


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def find_optimal_threshold_val(y_val: np.ndarray, prob_val: np.ndarray) -> float:
    """Find exact F1-maximizing threshold on Temporal Validation set (zero Test leakage)."""
    precs, recs, threshs = precision_recall_curve(y_val, prob_val)
    if len(threshs) == 0:
        return 0.5
    f1s = (2.0 * precs[:-1] * recs[:-1]) / (precs[:-1] + recs[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(threshs[best_idx], 1e-4, 0.9999))


def compute_metrics_row(
    dataset_key: str,
    dataset_title: str,
    group: str,
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    threshold_val: float,
    train_time_s: float,
    infer_time_s: float,
    tier1_filtered_pct: float = 0.0,
    tier1_recall: float = 1.0,
) -> dict[str, Any]:
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    if y_prob is not None and len(np.unique(y_test)) > 1:
        auc_roc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
    else:
        auc_roc = float("nan")
        pr_auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, (fp + tn)))
    ms_per_req = float((infer_time_s * 1000.0) / max(1, len(y_test)))

    return {
        "dataset_key": dataset_key,
        "dataset_title": dataset_title,
        "group": group,
        "model": model_name,
        "threshold_val": round(threshold_val, 4),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "auc_roc": auc_roc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "train_time_s": round(train_time_s, 3),
        "infer_ms_per_req": ms_per_req,
        "tier1_filtered_pct": round(tier1_filtered_pct, 2),
        "tier1_recall": round(tier1_recall, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


class BottleneckAutoencoder(nn.Module):
    """Tier-1 GPU Unsupervised Anomaly Filter & Latent Manifold Extractor (trained on y=0)."""

    def __init__(self, input_dim: int, latent_dim: int = 10) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        h1 = max(48, min(128, input_dim * 2))
        h2 = max(24, min(48, input_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.GELU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.GELU(),
            nn.Linear(h2, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode_and_score(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        diff = x - recon
        mse = torch.mean(diff * diff, dim=1)
        max_err = torch.max(torch.abs(diff), dim=1).values
        score = mse + 0.20 * max_err
        meta = torch.cat([mse.unsqueeze(1), max_err.unsqueeze(1), z], dim=1)
        return score, meta


def extract_ae_outputs(
    model: BottleneckAutoencoder,
    X_num: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(X_num)
    k_meta = 2 + model.latent_dim
    scores = np.empty(n, dtype=np.float32)
    metas = np.empty((n, k_meta), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            bx = torch.from_numpy(X_num[i : i + batch_size]).to(device, non_blocking=True)
            sc, mt = model.encode_and_score(bx)
            scores[i : i + batch_size] = sc.cpu().numpy()
            metas[i : i + batch_size] = mt.cpu().numpy()
    return scores, metas


def select_recall_preserving_cutoff(
    s1_val: np.ndarray,
    y_val: np.ndarray,
    min_val_recall: float = 0.88,
    candidate_pcts: tuple[int, ...] = (65, 60, 55, 50, 45, 40, 35),
) -> tuple[float, int, float]:
    """Choose highest traffic-skipping percentile on Validation retaining >= min_val_recall."""
    total_pos = max(1, int(y_val.sum()))
    for pct in candidate_pcts:
        tau = float(np.percentile(s1_val, pct))
        rec = float(y_val[s1_val >= tau].sum() / total_pos)
        if rec >= min_val_recall:
            return tau, pct, rec
    # Fallback to conservative 35% filter so cascade always skips >=35% easy normal traffic
    pct = 35
    tau = float(np.percentile(s1_val, pct))
    rec = float(y_val[s1_val >= tau].sum() / total_pos)
    return tau, pct, rec


def build_tabnet_classifier(
    TabNetClassifier: Any,
    cat_idxs: list[int],
    cat_dims: list[int],
    device: torch.device,
) -> Any:
    cat_emb_dim: int | list[int] = (
        [min(12, max(2, (d + 1) // 4)) for d in cat_dims] if len(cat_idxs) > 0 else 1
    )
    return TabNetClassifier(
        n_d=32,
        n_a=32,
        n_steps=4,
        gamma=1.3,
        n_independent=2,
        n_shared=2,
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        cat_emb_dim=cat_emb_dim,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size": 8, "gamma": 0.85},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type="entmax",
        device_name="cuda" if device.type == "cuda" else "cpu",
        seed=42,
        verbose=0,
    )


def run_full_benchmark_on_dataset(data: Any, output_dir: str = "/kaggle/working") -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    TabNetClassifier = ensure_tabnet()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(42)
    torch.manual_seed(42)

    tr_end = data.train_end
    va_end = data.val_end
    num_cnt = data.num_count

    X_tr_tab = data.X_tab[:tr_end]
    X_va_tab = data.X_tab[tr_end:va_end]
    X_te_tab = data.X_tab[va_end:]

    X_tr_num = np.ascontiguousarray(X_tr_tab[:, :num_cnt])
    X_va_num = np.ascontiguousarray(X_va_tab[:, :num_cnt])
    X_te_num = np.ascontiguousarray(X_te_tab[:, :num_cnt])

    X_tr_tree = data.X_raw_tree[:tr_end]
    X_va_tree = data.X_raw_tree[tr_end:va_end]
    X_te_tree = data.X_raw_tree[va_end:]

    y_tr = data.y_all[:tr_end]
    y_va = data.y_all[tr_end:va_end]
    y_te = data.y_all[va_end:]

    pos_tr = int(y_tr.sum())
    neg_tr = int(len(y_tr) - pos_tr)
    scale_pos = float(np.clip(np.sqrt(neg_tr / max(1, pos_tr)), 2.0, 20.0))

    print("==================================================================")
    print(f"BENCHMARK DATASET : {data.dataset_title}")
    print(f"Device            : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Features          : {len(data.feature_names)} ({num_cnt} continuous + {len(data.cat_idxs)} categorical embeddings)")
    print(f"Train / Val / Test: {len(y_tr):,} / {len(y_va):,} / {len(y_te):,} (Test Fraud: {int(y_te.sum()):,} | {100*y_te.mean():.3f}%)")
    print("==================================================================")

    rows: list[dict[str, Any]] = []
    G_BASE = "1. Baseline (Quy tắc cứng)"
    G_T1 = "2. Tầng 1 Độc lập (Ablation)"
    G_1T = "3. Mô hình 1 Tầng (Độc lập)"
    G_HYB = "4. Mô hình Học sâu Lai 2 Tầng"

    # ------------------------------------------------------------------
    # 01. Rule-Based Baseline
    # ------------------------------------------------------------------
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_BASE,
            "01. Rule-Based (Quy tắc cứng)",
            y_te, data.rule_pred_test, data.rule_pred_test.astype(np.float32),
            threshold_val=0.5, train_time_s=0.0, infer_time_s=0.0005,
        )
    )

    # ------------------------------------------------------------------
    # 02. Tier-1 Standalone: Lightweight Behavioral Isolation Forest
    # ------------------------------------------------------------------
    behav_idx = data.behav_indices
    X_tr_behav_norm = np.ascontiguousarray(X_tr_num[y_tr == 0][:, behav_idx])
    X_tr_behav_all = np.ascontiguousarray(X_tr_num[:, behav_idx])
    X_va_behav = np.ascontiguousarray(X_va_num[:, behav_idx])
    X_te_behav = np.ascontiguousarray(X_te_num[:, behav_idx])

    t0 = time.perf_counter()
    if_tier1 = IsolationForest(
        n_estimators=60, max_samples=min(1024, len(X_tr_behav_norm)),
        contamination="auto", random_state=42, n_jobs=-1,
    )
    if_tier1.fit(X_tr_behav_norm)
    t_if_train = time.perf_counter() - t0

    if_tr_scores = -if_tier1.score_samples(X_tr_behav_all).astype(np.float32)
    if_va_scores = -if_tier1.score_samples(X_va_behav).astype(np.float32)
    if_va_norm = (if_va_scores - if_va_scores.min()) / (if_va_scores.max() - if_va_scores.min() + 1e-6)
    th_if_solo = find_optimal_threshold_val(y_va, if_va_norm)

    t0 = time.perf_counter()
    if_te_scores_solo = -if_tier1.score_samples(X_te_behav).astype(np.float32)
    t_if_infer = time.perf_counter() - t0
    if_te_norm = (if_te_scores_solo - if_va_scores.min()) / (if_va_scores.max() - if_va_scores.min() + 1e-6)
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_T1,
            "02. Isolation Forest (Tầng 1 độc lập)",
            y_te, (if_te_norm >= th_if_solo).astype(np.int32), if_te_scores_solo,
            th_if_solo, t_if_train, t_if_infer,
        )
    )

    # ------------------------------------------------------------------
    # 03. Tier-1 Standalone: GPU Bottleneck Autoencoder (y == 0)
    # ------------------------------------------------------------------
    sync_cuda()
    t0 = time.perf_counter()
    ae_model = BottleneckAutoencoder(num_cnt, latent_dim=10).to(device)
    ae_opt = torch.optim.AdamW(ae_model.parameters(), lr=2e-3, weight_decay=1e-4)
    ae_norm_mat = X_tr_num[y_tr == 0]
    ae_loader = DataLoader(
        TensorDataset(torch.from_numpy(ae_norm_mat)),
        batch_size=2048, shuffle=True, drop_last=len(ae_norm_mat) > 2048,
    )
    ae_model.train()
    for _ in range(10):
        for (bx,) in ae_loader:
            bx = bx.to(device, non_blocking=True)
            ae_opt.zero_grad()
            # Denoising bottleneck reconstruction on normal manifold
            noisy_bx = bx + 0.03 * torch.randn_like(bx)
            loss = torch.mean((bx - ae_model(noisy_bx)) ** 2)
            loss.backward()
            ae_opt.step()
    sync_cuda()
    t_ae_train = time.perf_counter() - t0

    ae_tr_scores, ae_tr_meta = extract_ae_outputs(ae_model, X_tr_num, device)
    ae_va_scores, ae_va_meta = extract_ae_outputs(ae_model, X_va_num, device)
    ae_va_norm = (ae_va_scores - ae_va_scores.min()) / (ae_va_scores.max() - ae_va_scores.min() + 1e-6)
    th_ae_solo = find_optimal_threshold_val(y_va, ae_va_norm)

    sync_cuda()
    t0 = time.perf_counter()
    ae_te_scores_solo, _ = extract_ae_outputs(ae_model, X_te_num, device)
    sync_cuda()
    t_ae_infer = time.perf_counter() - t0
    ae_te_norm = (ae_te_scores_solo - ae_va_scores.min()) / (ae_va_scores.max() - ae_va_scores.min() + 1e-6)
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_T1,
            "03. Bottleneck Autoencoder (Tầng 1 độc lập - GPU)",
            y_te, (ae_te_norm >= th_ae_solo).astype(np.int32), ae_te_scores_solo,
            th_ae_solo, t_ae_train, t_ae_infer,
        )
    )

    # ------------------------------------------------------------------
    # 04. Single-Stage Traditional ML: Random Forest (1-Tier)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    rf_clf = RandomForestClassifier(
        n_estimators=160, max_depth=16, min_samples_leaf=10,
        class_weight={0: 1.0, 1: scale_pos}, n_jobs=-1, random_state=42,
    )
    rf_clf.fit(X_tr_tree, y_tr)
    t_rf_train = time.perf_counter() - t0

    rf_va_prob = rf_clf.predict_proba(X_va_tree)[:, 1]
    th_rf = find_optimal_threshold_val(y_va, rf_va_prob)

    t0 = time.perf_counter()
    rf_te_prob = rf_clf.predict_proba(X_te_tree)[:, 1]
    rf_te_pred = (rf_te_prob >= th_rf).astype(np.int32)
    t_rf_infer = time.perf_counter() - t0
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_1T,
            "04. Random Forest (1 tầng - Học máy)",
            y_te, rf_te_pred, rf_te_prob, th_rf, t_rf_train, t_rf_infer,
        )
    )
    del rf_clf
    gc.collect()

    # ------------------------------------------------------------------
    # 05. Single-Stage Deep Learning: TabNet (1-Tier on 100% Traffic)
    # ------------------------------------------------------------------
    cls_weights = torch.tensor([1.0, float(scale_pos)], dtype=torch.float32, device=device)
    tabnet_crit_base = nn.CrossEntropyLoss(weight=cls_weights)

    def tabnet_loss_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return tabnet_crit_base(y_pred, y_true.long())

    sync_cuda()
    t0 = time.perf_counter()
    tabnet_1t = build_tabnet_classifier(TabNetClassifier, data.cat_idxs, data.cat_dims, device)
    tabnet_1t.fit(
        X_train=X_tr_tab, y_train=y_tr.astype(np.int64),
        eval_set=[(X_va_tab, y_va.astype(np.int64))],
        eval_name=["val"],
        eval_metric=["auc"],
        max_epochs=24,
        patience=6,
        batch_size=min(4096, max(512, len(X_tr_tab) // 10)),
        virtual_batch_size=512,
        num_workers=0,
        drop_last=False,
        loss_fn=tabnet_loss_fn,
    )
    sync_cuda()
    t_tab1_train = time.perf_counter() - t0

    tab1_va_prob = tabnet_1t.predict_proba(X_va_tab)[:, 1]
    th_tab1 = find_optimal_threshold_val(y_va, tab1_va_prob)

    sync_cuda()
    t0 = time.perf_counter()
    tab1_te_prob = tabnet_1t.predict_proba(X_te_tab)[:, 1]
    tab1_te_pred = (tab1_te_prob >= th_tab1).astype(np.int32)
    sync_cuda()
    t_tab1_infer = time.perf_counter() - t0
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_1T,
            "05. TabNet (1 tầng - Học sâu chú ý bảng)",
            y_te, tab1_te_pred, tab1_te_prob, th_tab1, t_tab1_train, t_tab1_infer,
        )
    )

    # ------------------------------------------------------------------
    # 06. Two-Tier Hybrid: IF + Specialized TabNet
    # ------------------------------------------------------------------
    tau1_if, _, _ = select_recall_preserving_cutoff(if_va_scores, y_va, min_val_recall=0.88)
    if_mean, if_std = float(if_tr_scores.mean()), float(if_tr_scores.std() + 1e-6)

    tr_if_mask = if_tr_scores >= tau1_if
    va_if_mask = if_va_scores >= tau1_if

    X_tr_if_t2 = np.hstack([((if_tr_scores[tr_if_mask] - if_mean) / if_std)[:, None], X_tr_tab[tr_if_mask]]).astype(np.float32)
    X_va_if_t2 = np.hstack([((if_va_scores[va_if_mask] - if_mean) / if_std)[:, None], X_va_tab[va_if_mask]]).astype(np.float32)
    cat_idxs_if = [idx + 1 for idx in data.cat_idxs]

    sync_cuda()
    t0 = time.perf_counter()
    tabnet_if_t2 = build_tabnet_classifier(TabNetClassifier, cat_idxs_if, data.cat_dims, device)
    tabnet_if_t2.fit(
        X_train=X_tr_if_t2, y_train=y_tr[tr_if_mask].astype(np.int64),
        eval_set=[(X_va_if_t2, y_va[va_if_mask].astype(np.int64))],
        eval_name=["val"],
        eval_metric=["auc"],
        max_epochs=24,
        patience=6,
        batch_size=min(4096, max(512, len(X_tr_if_t2) // 10)),
        virtual_batch_size=512,
        num_workers=0,
        drop_last=False,
        loss_fn=tabnet_loss_fn,
    )
    sync_cuda()
    t_if_tab_train = t_if_train + (time.perf_counter() - t0)
    del X_tr_if_t2

    # Calibrate decision threshold strictly on Validation cascade output
    if_va_min, if_va_max = float(if_va_scores.min()), float(if_va_scores.max())
    cas_if_va_prob = (0.01 * np.clip((if_va_scores - if_va_min) / (if_va_max - if_va_min + 1e-6), 0.0, 1.0)).astype(np.float32)
    cas_if_va_prob[va_if_mask] = tabnet_if_t2.predict_proba(X_va_if_t2)[:, 1]
    th_cas_if = find_optimal_threshold_val(y_va, cas_if_va_prob)
    del X_va_if_t2

    # True End-to-End Timed Inference on Test (Tier-1 IF on 100% + Tier-2 TabNet ONLY on suspects)
    sync_cuda()
    t0 = time.perf_counter()
    s_if_te_live = -if_tier1.score_samples(X_te_behav).astype(np.float32)
    susp_if_idx = np.flatnonzero(s_if_te_live >= tau1_if)
    cas_if_te_prob = (0.01 * np.clip((s_if_te_live - if_va_min) / (if_va_max - if_va_min + 1e-6), 0.0, 1.0)).astype(np.float32)
    if len(susp_if_idx) > 0:
        x_susp_if = np.hstack([((s_if_te_live[susp_if_idx] - if_mean) / if_std)[:, None], X_te_tab[susp_if_idx]]).astype(np.float32)
        cas_if_te_prob[susp_if_idx] = tabnet_if_t2.predict_proba(x_susp_if)[:, 1]
    cas_if_te_pred = (cas_if_te_prob >= th_cas_if).astype(np.int32)
    sync_cuda()
    t_if_tab_infer = time.perf_counter() - t0

    if_filt_pct = 100.0 * (1.0 - len(susp_if_idx) / max(1, len(y_te)))
    if_t1_rec = float(y_te[susp_if_idx].sum() / max(1, y_te.sum()))
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_HYB,
            "06. Mô hình Lai 2 Tầng: IF + TabNet",
            y_te, cas_if_te_pred, cas_if_te_prob, th_cas_if,
            t_if_tab_train, t_if_tab_infer, if_filt_pct, if_t1_rec,
        )
    )

    # ------------------------------------------------------------------
    # 07. Two-Tier Hybrid (Proposed Full-GPU): AE (Filter + Latent) + Specialized TabNet
    # ------------------------------------------------------------------
    tau1_ae, _, _ = select_recall_preserving_cutoff(ae_va_scores, y_va, min_val_recall=0.88)
    ae_meta_mean = ae_tr_meta.mean(axis=0, keepdims=True)
    ae_meta_std = ae_tr_meta.std(axis=0, keepdims=True) + 1e-6
    k_ae = ae_tr_meta.shape[1]

    tr_ae_mask = ae_tr_scores >= tau1_ae
    va_ae_mask = ae_va_scores >= tau1_ae

    X_tr_ae_t2 = np.hstack([
        np.clip((ae_tr_meta[tr_ae_mask] - ae_meta_mean) / ae_meta_std, -10.0, 10.0),
        X_tr_tab[tr_ae_mask],
    ]).astype(np.float32)
    X_va_ae_t2 = np.hstack([
        np.clip((ae_va_meta[va_ae_mask] - ae_meta_mean) / ae_meta_std, -10.0, 10.0),
        X_va_tab[va_ae_mask],
    ]).astype(np.float32)
    cat_idxs_ae = [idx + k_ae for idx in data.cat_idxs]

    sync_cuda()
    t0 = time.perf_counter()
    tabnet_ae_t2 = build_tabnet_classifier(TabNetClassifier, cat_idxs_ae, data.cat_dims, device)
    tabnet_ae_t2.fit(
        X_train=X_tr_ae_t2, y_train=y_tr[tr_ae_mask].astype(np.int64),
        eval_set=[(X_va_ae_t2, y_va[va_ae_mask].astype(np.int64))],
        eval_name=["val"],
        eval_metric=["auc"],
        max_epochs=24,
        patience=6,
        batch_size=min(4096, max(512, len(X_tr_ae_t2) // 10)),
        virtual_batch_size=512,
        num_workers=0,
        drop_last=False,
        loss_fn=tabnet_loss_fn,
    )
    sync_cuda()
    t_ae_tab_train = t_ae_train + (time.perf_counter() - t0)
    del X_tr_ae_t2

    ae_va_min, ae_va_max = float(ae_va_scores.min()), float(ae_va_scores.max())
    cas_ae_va_prob = (0.01 * np.clip((ae_va_scores - ae_va_min) / (ae_va_max - ae_va_min + 1e-6), 0.0, 1.0)).astype(np.float32)
    cas_ae_va_prob[va_ae_mask] = tabnet_ae_t2.predict_proba(X_va_ae_t2)[:, 1]
    th_cas_ae = find_optimal_threshold_val(y_va, cas_ae_va_prob)
    del X_va_ae_t2

    # True End-to-End GPU Timed Inference on Test (Tier-1 AE on 100% + Tier-2 TabNet ONLY on suspects)
    sync_cuda()
    t0 = time.perf_counter()
    s_ae_te_live, meta_ae_te_live = extract_ae_outputs(ae_model, X_te_num, device)
    susp_ae_idx = np.flatnonzero(s_ae_te_live >= tau1_ae)
    cas_ae_te_prob = (0.01 * np.clip((s_ae_te_live - ae_va_min) / (ae_va_max - ae_va_min + 1e-6), 0.0, 1.0)).astype(np.float32)
    if len(susp_ae_idx) > 0:
        norm_meta_susp = np.clip((meta_ae_te_live[susp_ae_idx] - ae_meta_mean) / ae_meta_std, -10.0, 10.0)
        x_susp_ae = np.hstack([norm_meta_susp, X_te_tab[susp_ae_idx]]).astype(np.float32)
        cas_ae_te_prob[susp_ae_idx] = tabnet_ae_t2.predict_proba(x_susp_ae)[:, 1]
    cas_ae_te_pred = (cas_ae_te_prob >= th_cas_ae).astype(np.int32)
    sync_cuda()
    t_ae_tab_infer = time.perf_counter() - t0

    ae_filt_pct = 100.0 * (1.0 - len(susp_ae_idx) / max(1, len(y_te)))
    ae_t1_rec = float(y_te[susp_ae_idx].sum() / max(1, y_te.sum()))
    rows.append(
        compute_metrics_row(
            data.dataset_key, data.dataset_title, G_HYB,
            "07. Mô hình Lai 2 Tầng: AE + TabNet (Đề xuất - Full-GPU)",
            y_te, cas_ae_te_pred, cas_ae_te_prob, th_cas_ae,
            t_ae_tab_train, t_ae_tab_infer, ae_filt_pct, ae_t1_rec,
        )
    )

    # Save TabNet Attention Masks (both 1-Tier & Hybrid Tier-2)
    ae_meta_names = ["ae_recon_mse", "ae_max_err"] + [f"ae_latent_{i}" for i in range(ae_model.latent_dim)]
    hybrid_feat_names = ae_meta_names + data.feature_names
    imp_1t = sorted(
        zip(data.feature_names, [float(v) for v in tabnet_1t.feature_importances_]),
        key=lambda x: x[1], reverse=True,
    )
    imp_hyb = sorted(
        zip(hybrid_feat_names, [float(v) for v in tabnet_ae_t2.feature_importances_]),
        key=lambda x: x[1], reverse=True,
    )
    with open(os.path.join(output_dir, f"tabnet_attention_{data.dataset_key}.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": data.dataset_key,
                "tabnet_1tier_top_attention": imp_1t[:20],
                "hybrid_ae_tabnet_top_attention": imp_hyb[:20],
            },
            f,
            indent=2,
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(output_dir, f"benchmark_results_{data.dataset_key}.csv"), index=False)

    print("\n================ FOCUSED HYBRID BENCHMARK SUMMARY ================")
    disp_cols = [
        "model", "precision", "recall", "f1_score",
        "auc_roc", "pr_auc", "fpr", "train_time_s", "infer_ms_per_req", "tier1_filtered_pct", "tier1_recall",
    ]
    print(res_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if data.dataset_key == "ieee_cis":
        joblib.dump(if_tier1, os.path.join(output_dir, "if_tier1.pkl"))
        torch.save(ae_model.state_dict(), os.path.join(output_dir, "ae_tier1.pt"))
        tabnet_ae_t2.save_model(os.path.join(output_dir, "tabnet_tier2"))
        res_df.to_csv(os.path.join(output_dir, "experiment_results_final.csv"), index=False)
        print("\nSaved IEEE-CIS production weights (ae_tier1.pt, if_tier1.pkl, tabnet_tier2.zip).")

    return res_df

# ==================== ENTRYPOINT ====================
if __name__ == '__main__':
    t_all = time.perf_counter()
    dataset_obj = load_dataset('ulb_creditcard', '/kaggle/input')
    run_full_benchmark_on_dataset(dataset_obj, '/kaggle/working')
    print(f'\nTotal Wall-Clock Execution Time: {time.perf_counter() - t_all:.1f}s')
