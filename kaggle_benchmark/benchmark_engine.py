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

from __future__ import annotations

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
