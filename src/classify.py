"""Layer 2 的後半段：风格分类与 LOPO 评估（Objective 4，70% 目标挂在这里）。

支援两套模式：
    python -m src.classify [--tag NAME] [--seeds 5] [--no-lstm]        # v1.0 三分类（保留作对照）
    python -m src.classify --v11 [--tag NAME] [--seeds 5] [--no-lstm]  # v1.1 双是非侦测器（Expressive + Vigilant）

v1.1 的核心改进：
    1. 任务解耦：拆成 Expressive 侦测器（有/无社交情绪表达）与 Vigilant 侦测器（有/无持续扫视），
       两者皆无即 Calm and Reserved，两者同时触发也不会像 v1.0 那样互相污染标签。
    2. 特征分家：Expressive 只吃嘴部活跃与行程相对表情/身体特征；Vigilant 只吃看镜时间分散度
       （10s/15s 子块覆盖率）与子块中位转头速度/幅度，过滤单次路口转弯造成的假警觉尖峰。
    3. 复杂度控制：小样本下限制 RF 树深（max_depth=4），SVM 同时比较 RBF 与线性核，加上 LSTM 对照组。
"""

import argparse
import datetime
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import cues
from .features import TRIM_S, WINDOW_S, drop_flipped_pose

ROOT = cues.ROOT
LABELED_PATH = os.path.join(ROOT, "data", "features", "labeled_windows.csv")
LABELED_V11_PATH = os.path.join(ROOT, "data", "features", "labeled_windows_v11.csv")
WINDOWS_PATH = os.path.join(ROOT, "data", "features", "windows.csv")
PRED_PATH = os.path.join(ROOT, "data", "features", "predictions.csv")
MODEL_PATH = os.path.join(ROOT, "models", "style_classifier.joblib")

STYLES = ["Expressive", "Vigilant", "Calm and Reserved"]
TARGET = 0.70
V11_THRESHOLD = 0.60   # 抵消 class_weight=balanced 造成的过度误报，0.05-0.95 扫描下 V 与 Calm 综合最优

BASE = ["mar_std", "mar_active_ratio", "jaw_std", "jaw_active_ratio",
        "mirror_left_rate", "mirror_right_rate",
        "head_yaw_std", "head_yaw_range", "head_speed_mean", "pitch_std",
        "expr_mean", "expr_std", "body_mean", "body_std"]
BLEND = BASE + ["bs_smile_mean", "bs_browdown_mean", "bs_eyesquint_mean"]

# v1.1 专职特征集（加入姿态门控嘴部特征消除侧头透视误报，以及 3s 持续点头律动捕捉肢体外放）
E_FEATS = ["mar_gated_04", "mar_gated_ratio", "mouth_bs_gated_mean",
           "body_rel", "pitch_groove"]
V_FEATS = ["mirror_spread_15s", "mirror_spread_10s", "mirror_total_rate",
           "yaw_blk_med_std", "speed_blk_med", "speed_blk_p33"]

# LSTM 吃的逐帧讯号，以及时间分格
SEQ_CHANNELS = ["dyaw", "dpitch", "mar", "jawOpen", "expr", "body_move"]
SEQ_BIN_S = 0.5


# --------------------------------------------------------------------------
# 模型定义
# --------------------------------------------------------------------------

def make_rf(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                               class_weight="balanced", random_state=seed))


def make_svm(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))


def make_rf_v11(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, max_depth=4,
                               min_samples_leaf=2, class_weight="balanced",
                               random_state=seed))


def make_svm_rbf_v11(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SVC(kernel="rbf", C=0.5, gamma="scale", class_weight="balanced"))


def make_svm_lin_v11(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SVC(kernel="linear", C=0.2, class_weight="balanced"))


# --------------------------------------------------------------------------
# 评估工具
# --------------------------------------------------------------------------

def scores(y_true, y_pred, classes):
    """多分类整体指标。macro 平均只算资料里真的出现过的类别。"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=classes,
                                           average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=classes,
                                     average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=classes,
                             average="macro", zero_division=0),
    }


def binary_scores(y_true, y_pred, y_score):
    """二分类侦测器指标（含正类 F1、macro F1 与 ROC-AUC）。"""
    auc = roc_auc_score(y_true, y_score) if len(set(y_true)) >= 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(auc),
    }


def summarise(runs):
    """多个 seed 的结果取平均与标准差。"""
    keys = runs[0]["overall"].keys()
    return {k: {"mean": float(np.mean([r["overall"][k] for r in runs])),
                "sd": float(np.std([r["overall"][k] for r in runs]))}
            for k in keys}


def cross_validate(make_model, X, y, groups, seed, classes):
    """v1.0 多分类 LOPO。"""
    pred = np.empty(len(y), dtype=object)
    folds = {}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = make_model(seed).fit(X.iloc[train], y[train])
        pred[test] = model.predict(X.iloc[test])
        folds[str(groups[test][0])] = accuracy_score(y[test], pred[test])
    return {"overall": scores(y, pred, classes), "folds": folds, "pred": pred}


def binary_cross_validate(make_model, X, y, groups, seed, threshold=0.5):
    """v1.1 二分类 LOPO，同时回传连续分数供算 ROC-AUC 与双侦测器合成。"""
    pred = np.zeros(len(y), dtype=int)
    score = np.zeros(len(y), dtype=float)
    folds = {}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = make_model(seed).fit(X.iloc[train], y[train])
        if hasattr(model, "predict_proba"):
            classes = list(model.classes_)
            pos_idx = classes.index(1) if 1 in classes else -1
            score[test] = model.predict_proba(X.iloc[test])[:, pos_idx]
        else:
            raw = model.decision_function(X.iloc[test])
            score[test] = 1.0 / (1.0 + np.exp(-raw))
        pred[test] = (score[test] >= threshold).astype(int)
        folds[str(groups[test][0])] = float(accuracy_score(y[test], pred[test]))
    return {"overall": binary_scores(y, pred, score),
            "folds": folds, "pred": pred, "score": score}


# --------------------------------------------------------------------------
# LSTM（对照组）
# --------------------------------------------------------------------------

def load_sequences(labeled):
    """每个标注窗口切出一段 (120, 6) 的时序，处理方式与 features.py 一致。"""
    cache = {}
    n_steps = int(WINDOW_S / SEQ_BIN_S)
    seqs = []
    for _, w in labeled.iterrows():
        if w.video not in cache:
            f = pd.read_csv(os.path.join(ROOT, "data", "interim",
                                         f"{w.video}_frames.csv"))
            f = drop_flipped_pose(f)
            f["expr"] = cues.blendshape_expressiveness(f)
            t = f.time_s.to_numpy()
            trimmed = f[(t >= TRIM_S) & (t <= t[-1] - TRIM_S)]
            f["dyaw"] = f.yaw - trimmed.yaw.median()
            f["dpitch"] = f.pitch - trimmed.pitch.median()
            cache[w.video] = f
        f = cache[w.video]
        seg = f[(f.time_s >= w.t_start) & (f.time_s < w.t_end)].copy()
        seg["bin"] = ((seg.time_s - w.t_start) // SEQ_BIN_S).astype(int)
        binned = (seg.groupby("bin")[SEQ_CHANNELS].mean()
                  .reindex(range(n_steps)).ffill().bfill().fillna(0.0))
        seqs.append(binned.to_numpy(dtype=np.float32))
    return np.stack(seqs)


def lstm_cross_validate(seqs, y, groups, seed, classes, epochs=60):
    """v1.0 三分类 LSTM 对照。"""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 32, batch_first=True)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(32, n_out)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(self.drop(h[-1]))

    index = {c: i for i, c in enumerate(classes)}
    yi = np.array([index[v] for v in y])
    pred = np.empty(len(y), dtype=object)
    folds = {}
    for train, test in LeaveOneGroupOut().split(seqs, yi, groups):
        torch.manual_seed(seed)
        np.random.seed(seed)
        mu = seqs[train].reshape(-1, seqs.shape[2]).mean(0)
        sd = seqs[train].reshape(-1, seqs.shape[2]).std(0) + 1e-6
        xtr = torch.tensor((seqs[train] - mu) / sd)
        xte = torch.tensor((seqs[test] - mu) / sd)
        ytr = torch.tensor(yi[train])
        counts = np.bincount(yi[train], minlength=len(classes)).astype(float)
        weight = torch.tensor(len(train) / (len(classes) * np.maximum(counts, 1)),
                              dtype=torch.float32)

        net = Net(seqs.shape[2], len(classes))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        for _ in range(epochs):
            net.train()
            order = torch.randperm(len(train))
            for b in range(0, len(train), 16):
                idx = order[b:b + 16]
                opt.zero_grad()
                loss_fn(net(xtr[idx]), ytr[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            out = net(xte).argmax(1).numpy()
        pred[test] = [classes[i] for i in out]
        folds[str(groups[test][0])] = accuracy_score(y[test], pred[test])
    return {"overall": scores(y, pred, classes), "folds": folds, "pred": pred}


def lstm_binary_cross_validate(seqs, y, groups, seed, epochs=60):
    """v1.1 二分类 LSTM 对照。"""
    import torch
    from torch import nn

    class BinNet(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 32, batch_first=True)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(self.drop(h[-1])).squeeze(-1)

    yi = y.astype(np.float32)
    pred = np.zeros(len(y), dtype=int)
    score = np.zeros(len(y), dtype=float)
    folds = {}
    for train, test in LeaveOneGroupOut().split(seqs, y, groups):
        torch.manual_seed(seed)
        np.random.seed(seed)
        mu = seqs[train].reshape(-1, seqs.shape[2]).mean(0)
        sd = seqs[train].reshape(-1, seqs.shape[2]).std(0) + 1e-6
        xtr = torch.tensor((seqs[train] - mu) / sd)
        xte = torch.tensor((seqs[test] - mu) / sd)
        ytr = torch.tensor(yi[train])
        pos = max(float(yi[train].sum()), 1.0)
        neg = max(float(len(train) - yi[train].sum()), 1.0)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

        net = BinNet(seqs.shape[2])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        for _ in range(epochs):
            net.train()
            order = torch.randperm(len(train))
            for b in range(0, len(train), 16):
                idx = order[b:b + 16]
                opt.zero_grad()
                loss_fn(net(xtr[idx]), ytr[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            prob = torch.sigmoid(net(xte)).numpy()
        score[test] = prob
        pred[test] = (prob >= 0.5).astype(int)
        folds[str(groups[test][0])] = float(accuracy_score(y[test], pred[test]))
    return {"overall": binary_scores(y, pred, score),
            "folds": folds, "pred": pred, "score": score}


# --------------------------------------------------------------------------
# 绘图工具
# --------------------------------------------------------------------------

def plot_confusions(results, y, classes, path):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.4))
    for ax, (name, pred) in zip(np.atleast_1d(axes), results.items()):
        cm = confusion_matrix(y, pred, labels=classes)
        ax.imshow(cm, cmap="Blues")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        short = [str(c).split(" ")[0] for c in classes]
        ax.set_xticks(range(len(classes)), short)
        ax.set_yticks(range(len(classes)), short)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(imp, path, title="RF permutation importance"):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color="#1D5FD1")
    ax.set_xlabel("mean drop in accuracy when shuffled (held out folds)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_dual_importance(imp_e, imp_v, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, imp, title in ((axes[0], imp_e.sort_values(), "Expressive detector (RF)"),
                           (axes[1], imp_v.sort_values(), "Vigilant detector (RF)")):
        ax.barh(imp.index, imp.values, color="#1D5FD1")
        ax.set_xlabel("accuracy drop on held-out folds")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# 双侦测器合成主风格（给报告与云端共用）
# --------------------------------------------------------------------------

def combine_dual_predictions(prob_e, prob_v, threshold_e=0.5, threshold_v=0.5):
    """由两颗二分类侦测器的机率合成报告要用的单一主风格与信心分数。"""
    styles, confs = [], []
    for pe, pv in zip(prob_e, prob_v):
        ie = pe >= threshold_e
        iv = pv >= threshold_v
        if not ie and not iv:
            styles.append("Calm and Reserved")
            confs.append(round(float(1.0 - max(pe, pv)), 3))
        elif ie and not iv:
            styles.append("Expressive")
            confs.append(round(float(pe), 3))
        elif iv and not ie:
            styles.append("Vigilant")
            confs.append(round(float(pv), 3))
        else:
            styles.append("Expressive" if pe >= pv else "Vigilant")
            confs.append(round(float(max(pe, pv)), 3))
    return styles, confs


# --------------------------------------------------------------------------
# v1.1 主流程（双是非侦测器）
# --------------------------------------------------------------------------

def run_v11(args):
    if not os.path.exists(LABELED_V11_PATH):
        raise SystemExit("no labeled_windows_v11.csv, run `python -m src.labels join --v11` first")
    df = pd.read_csv(LABELED_V11_PATH)
    source = df["label_source"].iloc[0] if "label_source" in df else "human_v11"

    if df.person.nunique() >= 2:
        groups, scheme = df.person.to_numpy(), "leave one person out"
    else:
        groups, scheme = df.video.to_numpy(), "leave one trip out (only 1 person)"

    tag = args.tag or f"v11_{datetime.date.today().isoformat()}"
    out_dir = os.path.join(ROOT, "results", tag)
    os.makedirs(out_dir, exist_ok=True)

    ye = df["is_expressive"].to_numpy(dtype=int)
    yv = df["is_vigilant"].to_numpy(dtype=int)
    print(f"[v1.1] windows {len(df)}  persons {df.person.nunique()}  ({scheme})")
    print(f"       Expressive pos {ye.sum()}/{len(ye)} ({100*ye.mean():.1f}%) | "
          f"Vigilant pos {yv.sum()}/{len(yv)} ({100*yv.mean():.1f}%)")

    seqs = None
    lstm_note = ""
    if args.no_lstm:
        lstm_note = "skipped (--no-lstm)"
    else:
        try:
            import torch  # noqa: F401
            seqs = load_sequences(df)
        except ImportError:
            lstm_note = "skipped (torch not installed)"

    metrics = {
        "protocol": "v1.1_dual_binary",
        "threshold": V11_THRESHOLD,
        "label_source": source,
        "scheme": scheme,
        "n_windows": int(len(df)),
        "n_groups": int(len(set(groups))),
        "tasks": {},
    }
    oof = df[["video", "person", "window", "t_start", "t_end",
              "is_expressive", "is_vigilant", "label", "context"]].copy()

    task_defs = [
        ("Expressive", "e", ye, E_FEATS),
        ("Vigilant", "v", yv, V_FEATS),
    ]
    best_oof_score = {}
    best_oof_pred = {}
    best_model_Info = {}

    for tname, short, y_bin, feats in task_defs:
        print(f"\n--- {tname} detector (dedicated {len(feats)} features vs old 14 BASE) ---")
        maj = int(pd.Series(y_bin).value_counts().idxmax())
        maj_acc = float(accuracy_score(y_bin, np.full(len(y_bin), maj)))
        t_metrics = {
            "pos_count": int(y_bin.sum()),
            "neg_count": int(len(y_bin) - y_bin.sum()),
            "majority_baseline_acc": maj_acc,
            "features": feats,
            "models": {},
        }

        candidates = [
            ("RF_DEDICATED", make_rf_v11, feats, args.seeds),
            ("SVM_RBF_DEDICATED", make_svm_rbf_v11, feats, 1),
            ("SVM_LIN_DEDICATED", make_svm_lin_v11, feats, 1),
            ("RF_OLD_BASE14", make_rf, BASE, args.seeds),
        ]
        for mname, make_fn, fcols, n_seeds in candidates:
            thr = V11_THRESHOLD if mname.endswith("DEDICATED") else 0.5
            runs = [binary_cross_validate(make_fn, df[fcols], y_bin, groups, s, threshold=thr)
                    for s in range(n_seeds)]
            t_metrics["models"][mname] = {
                "summary": summarise(runs),
                "folds_seed0": runs[0]["folds"],
            }
            oof[f"pred_{short}_{mname}"] = runs[0]["pred"]
            oof[f"score_{short}_{mname}"] = np.round(runs[0]["score"], 4)
            s = t_metrics["models"][mname]["summary"]
            print(f"  {mname:18s} acc {s['accuracy']['mean']:.3f}±{s['accuracy']['sd']:.3f}"
                  f"  F1 {s['f1']['mean']:.3f}  AUC {s['roc_auc']['mean']:.3f}")

        if seqs is not None:
            runs = [lstm_binary_cross_validate(seqs, y_bin, groups, s)
                    for s in range(args.seeds)]
            t_metrics["models"]["LSTM_seq"] = {
                "summary": summarise(runs),
                "folds_seed0": runs[0]["folds"],
            }
            oof[f"pred_{short}_LSTM_seq"] = runs[0]["pred"]
            s = t_metrics["models"]["LSTM_seq"]["summary"]
            print(f"  {'LSTM_seq':18s} acc {s['accuracy']['mean']:.3f}±{s['accuracy']['sd']:.3f}"
                  f"  F1 {s['f1']['mean']:.3f}  AUC {s['roc_auc']['mean']:.3f}")
        elif lstm_note:
            t_metrics["lstm_note"] = lstm_note

        # 从三个专职主线模型（RF / SVM_RBF / SVM_LIN）挑 LOPO 准确率最高者（平手比 AUC）作为部署代表
        main_keys = ["RF_DEDICATED", "SVM_RBF_DEDICATED", "SVM_LIN_DEDICATED"]
        best_key = max(main_keys, key=lambda k: (
            t_metrics["models"][k]["summary"]["accuracy"]["mean"],
            t_metrics["models"][k]["summary"]["roc_auc"]["mean"],
        ))
        t_metrics["selected_model"] = best_key
        best_oof_score[short] = oof[f"score_{short}_{best_key}"].to_numpy()
        best_oof_pred[short] = oof[f"pred_{short}_{best_key}"].to_numpy()
        best_model_Info[short] = best_key

        # 专职 RF 的 permutation importance
        imps = []
        for tr, te in LeaveOneGroupOut().split(df, y_bin, groups):
            m = make_rf_v11(0).fit(df[feats].iloc[tr], y_bin[tr])
            r = permutation_importance(m, df[feats].iloc[te], y_bin[te],
                                       n_repeats=10, random_state=0)
            imps.append(r.importances_mean)
        imp_series = pd.Series(np.mean(imps, axis=0), index=feats)
        t_metrics["rf_permutation_importance"] = imp_series.round(4).to_dict()
        metrics["tasks"][tname] = t_metrics

    # 路口（context 含 J）对 Vigilant 误报率的诊断
    ctx_col = df["context"].fillna("").astype(str)
    has_j = ctx_col.map(lambda s: "J" in s.split())
    v0_j = (yv == 0) & has_j
    v0_noj = (yv == 0) & (~has_j)
    if v0_j.sum() > 0 and v0_noj.sum() > 0:
        metrics["junction_false_positive_check"] = {
            "n_calm_with_J": int(v0_j.sum()),
            "n_calm_without_J": int(v0_noj.sum()),
            "RF_OLD_BASE14_fpr_with_J": float(oof.loc[v0_j, "pred_v_RF_OLD_BASE14"].mean()),
            "RF_OLD_BASE14_fpr_no_J": float(oof.loc[v0_noj, "pred_v_RF_OLD_BASE14"].mean()),
            "RF_DEDICATED_fpr_with_J": float(oof.loc[v0_j, "pred_v_RF_DEDICATED"].mean()),
            "RF_DEDICATED_fpr_no_J": float(oof.loc[v0_noj, "pred_v_RF_DEDICATED"].mean()),
        }

    # Calm and Reserved 自动推导成绩（not Expressive 且 not Vigilant）
    yc = ((ye == 0) & (yv == 0)).astype(int)
    pc = ((best_oof_pred["e"] == 0) & (best_oof_pred["v"] == 0)).astype(int)
    sc = (1.0 - best_oof_score["e"]) * (1.0 - best_oof_score["v"])
    metrics["derived_calm"] = {
        "pos_count": int(yc.sum()),
        "majority_baseline_acc": float(max(yc.mean(), 1.0 - yc.mean())),
        "selected_pair": best_model_Info,
        **binary_scores(yc, pc, sc),
    }

    # 按协议第 5 节：在非 Both 的单一类别窗口上换算成三分类准确率（供与 v1.0 对照）
    single_mask = df["label"] != "Both"
    if single_mask.sum() > 0:
        comb_styles, _ = combine_dual_predictions(
            best_oof_score["e"][single_mask], best_oof_score["v"][single_mask],
            V11_THRESHOLD, V11_THRESHOLD)
        y3_true = df.loc[single_mask, "label"].to_numpy()
        present = [c for c in STYLES if c in set(y3_true)]
        metrics["derived_3class_excl_both"] = {
            "n_windows": int(single_mask.sum()),
            "selected_pair": best_model_Info,
            **scores(y3_true, np.array(comb_styles), present),
        }

    # 输出图表与评估报告
    oof.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, (title, yt, yp) in zip(axes, [
        (f"Expressive ({best_model_Info['e']})", ye, best_oof_pred["e"]),
        (f"Vigilant ({best_model_Info['v']})", yv, best_oof_pred["v"]),
    ]):
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["No (0)", "Yes (1)"])
        ax.set_yticks([0, 1], ["No (0)", "Yes (1)"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=130)
    plt.close(fig)

    imp_e = pd.Series(metrics["tasks"]["Expressive"]["rf_permutation_importance"])
    imp_v = pd.Series(metrics["tasks"]["Vigilant"]["rf_permutation_importance"])
    plot_dual_importance(imp_e, imp_v, os.path.join(out_dir, "feature_importance.png"))
    write_summary_v11(metrics, out_dir)

    # 训练最终双侦测器并保存模型包与全量窗口预测
    factory_map = {
        "RF_DEDICATED": make_rf_v11,
        "SVM_RBF_DEDICATED": make_svm_rbf_v11,
        "SVM_LIN_DEDICATED": make_svm_lin_v11,
    }
    final_e = factory_map[best_model_Info["e"]](42).fit(df[E_FEATS], ye)
    final_v = factory_map[best_model_Info["v"]](42).fit(df[V_FEATS], yv)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({
        "mode": "v11_dual",
        "expressive": {"model": final_e, "features": E_FEATS,
                       "model_type": best_model_Info["e"],
                       "threshold": V11_THRESHOLD},
        "vigilant": {"model": final_v, "features": V_FEATS,
                     "model_type": best_model_Info["v"],
                     "threshold": V11_THRESHOLD},
        "label_source": source,
        "trained_on": int(len(df)),
    }, MODEL_PATH)

    allw = pd.read_csv(WINDOWS_PATH)
    pe = score_model(final_e, allw[E_FEATS])
    pv = score_model(final_v, allw[V_FEATS])
    styles, confs = combine_dual_predictions(pe, pv, V11_THRESHOLD, V11_THRESHOLD)
    pred_df = pd.DataFrame({
        "video": allw.video,
        "window": allw.window,
        "style": styles,
        "confidence": confs,
        "prob_expressive": np.round(pe, 3),
        "prob_vigilant": np.round(pv, 3),
        "is_expressive": (pe >= V11_THRESHOLD).astype(int),
        "is_vigilant": (pv >= V11_THRESHOLD).astype(int),
        "label_source": source,
    })
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"\nresults -> {out_dir}")
    print(f"final dual model ({best_model_Info['e']} + {best_model_Info['v']}) -> {MODEL_PATH}")
    print(f"predictions for {len(pred_df)} windows -> {PRED_PATH}")


def score_model(model, X):
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        return model.predict_proba(X)[:, pos_idx]
    raw = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-raw))


def write_summary_v11(m, out_dir):
    lines = [
        "# Style classification results (v1.1 Dual Binary Detectors)",
        "",
        f"- 窗口数 {m['n_windows']}，验证方式 {m['scheme']}，共 {m['n_groups']} 折，判定门槛 `{m.get('threshold', 0.5):.2f}`",
        "",
    ]
    for tname in ("Expressive", "Vigilant"):
        tm = m["tasks"][tname]
        lines += [
            f"## {tname} 侦测器（正样本 {tm['pos_count']}/{m['n_windows']}，"
            f"majority baseline {tm['majority_baseline_acc']:.3f}）",
            "",
            f"选用特征：`{', '.join(tm['features'])}`",
            "",
            "| 模型 | accuracy | F1 (pos) | macro F1 | ROC-AUC |",
            "|---|---|---|---|---|",
        ]
        for k, v in tm["models"].items():
            s = v["summary"]
            lines.append(
                f"| {k} | {s['accuracy']['mean']:.3f} ± {s['accuracy']['sd']:.3f}"
                f" | {s['f1']['mean']:.3f} | {s['macro_f1']['mean']:.3f}"
                f" | {s['roc_auc']['mean']:.3f} |"
            )
        sel = tm["selected_model"]
        best_acc = tm["models"][sel]["summary"]["accuracy"]["mean"]
        lines += [
            "",
            f"- 最佳主线模型：**{sel}**（LOPO 准确率 **{best_acc:.1%}**，"
            f"{'达标 >=70%' if best_acc >= TARGET else '未达 70%'}）",
            "",
        ]

    if "derived_calm" in m:
        dc = m["derived_calm"]
        lines += [
            f"## Calm and Reserved 推导成绩（`not Expressive` 且 `not Vigilant`，正样本 {dc['pos_count']}/{m['n_windows']}，"
            f"majority baseline {dc['majority_baseline_acc']:.3f}）",
            "",
            f"- accuracy **{dc['accuracy']:.3f}** | precision **{dc['precision']:.3f}** | recall **{dc['recall']:.3f}**"
            f" | F1 (pos) **{dc['f1']:.3f}** | macro F1 **{dc['macro_f1']:.3f}** | ROC-AUC **{dc['roc_auc']:.3f}**",
            "",
        ]

    if "junction_false_positive_check" in m:
        jc = m["junction_false_positive_check"]
        lines += [
            "## 路口/转弯 (`J`) 抗误判检查（Calm `V=0` 窗口上的假阳性率）",
            "",
            f"- 旧 14 特征 (`RF_OLD_BASE14`)：无路口 {jc['RF_OLD_BASE14_fpr_no_J']:.1%} vs "
            f"有路口 {jc['RF_OLD_BASE14_fpr_with_J']:.1%}",
            f"- 新分散度特征 (`RF_DEDICATED`)：无路口 {jc['RF_DEDICATED_fpr_no_J']:.1%} vs "
            f"有路口 {jc['RF_DEDICATED_fpr_with_J']:.1%}",
            "",
        ]

    if "derived_3class_excl_both" in m:
        d3 = m["derived_3class_excl_both"]
        lines += [
            "## 换算三分类对照（排除 E+V 同时发生的窗口，对应协议 §5）",
            "",
            f"- 单一风格窗口数 {d3['n_windows']}：accuracy **{d3['accuracy']:.3f}**，"
            f"macro F1 **{d3['macro_f1']:.3f}**",
            "",
        ]

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# v1.0 主流程（原封不动保留）
# --------------------------------------------------------------------------

def write_summary(m, out_dir):
    rf = m["models"]["RF_BASE"]["summary"]["accuracy"]["mean"]
    lines = ["# Style classification results", ""]
    if m["label_source"] == "demo":
        lines += ["> **DEMO 标注。** 标注是从分类器自己的特征推出来的，以下所有数字",
                  "> 都是循环论证，只用来检查程式与报表格式，不是研究结果。", ""]
    lines += [f"- 窗口数 {m['n_windows']}，类别分布 {m['class_counts']}",
              f"- 验证方式 {m['scheme']}，共 {m['n_groups']} 折",
              f"- majority baseline 准确率 {m['majority_baseline']['accuracy']:.3f}", "",
              "| 模型 | accuracy | macro F1 | macro precision | macro recall |",
              "|---|---|---|---|---|"]
    for k, v in m["models"].items():
        s = v["summary"]
        cell = lambda x: f"{s[x]['mean']:.3f} ± {s[x]['sd']:.3f}"
        lines.append(f"| {k} | {cell('accuracy')} | {cell('macro_f1')} | "
                     f"{cell('macro_precision')} | {cell('macro_recall')} |")
    if "lstm_note" in m:
        lines.append(f"| LSTM_seq | {m['lstm_note']} | | | |")
    lines += ["", "## 70% 目标检查", ""]
    if m["label_source"] == "demo":
        lines.append("不适用：DEMO 标注下的准确率没有意义。")
    elif "only 1 person" in m["scheme"]:
        lines.append(f"RF (BASE) {rf:.1%}。注意只有一个人，这是跨趟而不是跨人的结果，"
                     "还不能当作 Objective 4 的证据。")
    else:
        lines.append(f"RF (BASE) {rf:.1%}，{'达标' if rf >= TARGET else '未达标'}"
                     f"（目标 {TARGET:.0%}）。")
    lines += ["", "## RF permutation importance（前 5）", ""]
    top = sorted(m["rf_permutation_importance"].items(), key=lambda kv: -kv[1])[:5]
    lines += [f"- {k} {v:.3f}" for k, v in top]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_v10(args):
    if not os.path.exists(LABELED_PATH):
        raise SystemExit("no labeled_windows.csv, run `python -m src.labels join` first")
    df = pd.read_csv(LABELED_PATH)
    source = df["label_source"].iloc[0] if "label_source" in df else "human"
    y = df["label"].to_numpy()
    classes = [c for c in STYLES if c in set(y)]

    if df.person.nunique() >= 2:
        groups, scheme = df.person.to_numpy(), "leave one person out"
    else:
        groups, scheme = df.video.to_numpy(), "leave one trip out (only 1 person)"

    tag = args.tag or ("DEMO_" if source == "demo" else "") + \
        datetime.date.today().isoformat()
    out_dir = os.path.join(ROOT, "results", tag)
    os.makedirs(out_dir, exist_ok=True)

    print(f"windows {len(df)}  classes {pd.Series(y).value_counts().to_dict()}")
    print(f"validation  {scheme}, {len(set(groups))} folds")
    if source == "demo":
        print("!! DEMO labels: every number below is circular, not a result")

    majority = pd.Series(y).value_counts().idxmax()
    metrics = {"label_source": source, "scheme": scheme,
               "n_windows": len(df), "n_groups": int(len(set(groups))),
               "class_counts": {k: int(v) for k, v in pd.Series(y).value_counts().items()},
               "majority_baseline": scores(y, np.full(len(y), majority), classes),
               "models": {}}

    oof = df[["video", "person", "window", "t_start", "t_end", "label"]].copy()
    first_pred = {}
    for feats_name, feats in (("BASE", BASE), ("BLEND", BLEND)):
        X = df[feats]
        for model_name, make, n_seeds in (("RF", make_rf, args.seeds),
                                          ("SVM", make_svm, 1)):
            runs = [cross_validate(make, X, y, groups, s, classes)
                    for s in range(n_seeds)]
            key = f"{model_name}_{feats_name}"
            metrics["models"][key] = {"summary": summarise(runs),
                                      "folds_seed0": runs[0]["folds"]}
            oof[f"pred_{key}"] = runs[0]["pred"]
            first_pred[key] = runs[0]["pred"]
            m = metrics["models"][key]["summary"]
            print(f"{key:10s} acc {m['accuracy']['mean']:.3f}±{m['accuracy']['sd']:.3f}"
                  f"  macroF1 {m['macro_f1']['mean']:.3f}")

    lstm_note = ""
    if args.no_lstm:
        lstm_note = "skipped (--no-lstm)"
    else:
        try:
            import torch  # noqa: F401
            seqs = load_sequences(df)
            runs = [lstm_cross_validate(seqs, y, groups, s, classes)
                    for s in range(args.seeds)]
            metrics["models"]["LSTM_seq"] = {"summary": summarise(runs),
                                             "folds_seed0": runs[0]["folds"]}
            oof["pred_LSTM_seq"] = runs[0]["pred"]
            m = metrics["models"]["LSTM_seq"]["summary"]
            print(f"LSTM_seq   acc {m['accuracy']['mean']:.3f}±{m['accuracy']['sd']:.3f}"
                  f"  macroF1 {m['macro_f1']['mean']:.3f}")
        except ImportError:
            lstm_note = "skipped (torch not installed)"
    if lstm_note:
        print(f"LSTM_seq   {lstm_note}")
        metrics["lstm_note"] = lstm_note

    imps = []
    for train, test in LeaveOneGroupOut().split(df, y, groups):
        model = make_rf(0).fit(df[BASE].iloc[train], y[train])
        r = permutation_importance(model, df[BASE].iloc[test], y[test],
                                   n_repeats=10, random_state=0)
        imps.append(r.importances_mean)
    importance = pd.Series(np.mean(imps, axis=0), index=BASE)
    metrics["rf_permutation_importance"] = importance.round(4).to_dict()

    oof.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    plot_confusions({"RF (BASE)": first_pred["RF_BASE"],
                     "SVM (BASE)": first_pred["SVM_BASE"]}, y, classes,
                    os.path.join(out_dir, "confusion.png"))
    plot_importance(importance, os.path.join(out_dir, "feature_importance.png"))
    write_summary(metrics, out_dir)

    final = make_rf(42).fit(df[BASE], y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": final, "features": BASE, "label_source": source,
                 "trained_on": len(df)}, MODEL_PATH)
    allw = pd.read_csv(WINDOWS_PATH)
    proba = final.predict_proba(allw[BASE])
    pred = pd.DataFrame({"video": allw.video, "window": allw.window,
                         "style": final.classes_[proba.argmax(1)],
                         "confidence": proba.max(1).round(3),
                         "label_source": source})
    pred.to_csv(PRED_PATH, index=False)
    print(f"\nresults -> {out_dir}")
    print(f"final model -> {MODEL_PATH}")
    print(f"predictions for {len(pred)} windows -> {PRED_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None,
                        help="results subfolder name, default is the date")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-lstm", action="store_true")
    parser.add_argument("--v11", action="store_true",
                        help="train and evaluate v1.1 dual binary detectors")
    args = parser.parse_args()
    if args.v11:
        run_v11(args)
    else:
        run_v10(args)


if __name__ == "__main__":
    main()
