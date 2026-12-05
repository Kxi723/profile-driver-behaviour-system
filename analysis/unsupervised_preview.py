"""P3 的先行观察。在还没有任何标注之前，先对 174 个窗口做一次非监督分群。

这不是正式实验，目的有三个：
    1. 看看锁定的特征集在没有 label 的情况下，能不能自己把行为模式
       （说话、扫视、安静）分开
    2. 让 Kxi 先看到 pipeline 眼中的资料长什麽样，再去标注
    3. 趁录影指南还改得动的时候，把资料品质的问题先挖出来

注意：所有窗口都是同一个人，所以分出来的群是「同一个人的不同行为模式」，
不是三种 driver style。要验证 style 必须有多个人（LOPO）。

输出到 analysis/preview/
    silhouette.txt        k = 2 到 5 的 silhouette 分数
    cluster_means.txt     每群的 z 分数特征均值，用来解读每群代表什麽
    pca_scatter.png       窗口在 PCA 空间的分布，颜色 = 群，标记形状 = 影片
    composition.png       每支影片的分群组成，以及时间轴色带
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "preview")
os.makedirs(OUT, exist_ok=True)

# 丢进分群的特征。不含 ear/face_valid 这类品质栏位，只留行为特征
FEATURES = ["mar_std", "mar_active_ratio", "jaw_std", "jaw_active_ratio",
            "mirror_left_rate", "mirror_right_rate",
            "head_yaw_std", "head_yaw_range", "head_speed_mean", "pitch_std",
            "expr_mean", "expr_std", "body_mean", "body_std"]

df = pd.read_csv(os.path.join(ROOT, "data", "features", "windows.csv"))
# 各特征量纲差很远（角度、比例、位移），分群前一定要标准化
X = StandardScaler().fit_transform(df[FEATURES])

# ---- 先看 k 取几群比较合理（silhouette 越高越好）--------------------------------
lines = []
for k in range(2, 6):
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    lines.append(f"k={k}  silhouette {silhouette_score(X, km.labels_):.3f}")
with open(os.path.join(OUT, "silhouette.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- 固定分三群来解读，对齐三类 taxonomy 的假设 ---------------------------------
km = KMeans(n_clusters=3, n_init=50, random_state=42).fit(X)
df["cluster"] = km.labels_

z = pd.DataFrame(X, columns=FEATURES)
z["cluster"] = km.labels_
means = z.groupby("cluster").mean().T.round(2)
counts = df["cluster"].value_counts().sort_index()
with open(os.path.join(OUT, "cluster_means.txt"), "w") as fh:
    fh.write("windows per cluster: "
             + ", ".join(f"C{i}={counts[i]}" for i in counts.index) + "\n\n")
    fh.write(means.to_string() + "\n")
print("\nwindows per cluster:", dict(counts))
print("\nz scored feature means per cluster:")
print(means.to_string())

# ---- 把 14 维压成 2 维画散布图 --------------------------------------------------
pca = PCA(n_components=2, random_state=42)
P = pca.fit_transform(X)
videos = sorted(df["video"].unique())
markers = ["o", "s", "^", "D", "v"]
colours = ["#C2417A", "#1B7F7F", "#5A5FA8"]

fig, ax = plt.subplots(figsize=(9, 7))
for vi, vid in enumerate(videos):
    m = df["video"] == vid
    ax.scatter(P[m, 0], P[m, 1], c=[colours[c] for c in df.loc[m, "cluster"]],
               marker=markers[vi], s=46, alpha=0.8, edgecolors="white",
               linewidths=0.5, label=vid)
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.0f}% var)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.0f}% var)")
ax.set_title("174 windows, colour = cluster, marker = trip")
ax.legend(fontsize=8, title="marker = video")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pca_scatter.png"), dpi=140)
plt.close(fig)

# ---- 每支影片的分群组成，以及各自的时间轴 ----------------------------------------
fig, axes = plt.subplots(len(videos) + 1, 1, figsize=(11, 2 + 1.1 * len(videos)),
                         gridspec_kw={"height_ratios": [2] + [1] * len(videos)})
bottom = np.zeros(len(videos))
for c in range(3):
    frac = [np.mean(df.loc[df["video"] == v, "cluster"] == c) for v in videos]
    axes[0].bar(videos, frac, bottom=bottom, color=colours[c], label=f"C{c}")
    bottom += frac
axes[0].set_ylabel("share of windows")
axes[0].set_title("cluster composition per trip")
axes[0].legend(fontsize=8, ncol=3)
axes[0].tick_params(axis="x", labelsize=8)

for vi, vid in enumerate(videos):
    ax = axes[vi + 1]
    sub = df[df["video"] == vid]
    for _, r in sub.iterrows():
        ax.barh(0, r["t_end"] - r["t_start"], left=r["t_start"],
                color=colours[int(r["cluster"])], alpha=0.55, height=0.8)
    ax.set_yticks([])
    ax.set_ylabel(vid.replace("test_data", "v").replace("Test_data", "v1"),
                  rotation=0, ha="right", va="center", fontsize=9)
    ax.set_xlim(0, df["t_end"].max())
axes[-1].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "composition.png"), dpi=140)
plt.close(fig)

# ---- PC1 的 loadings：主轴到底在量什麽 -------------------------------------------
loadings = pd.Series(pca.components_[0], index=FEATURES).sort_values()
print("\nPC1 loadings (what the main axis measures):")
print(loadings.round(2).to_string())
with open(os.path.join(OUT, "cluster_means.txt"), "a") as fh:
    fh.write("\nPC1 loadings:\n" + loadings.round(2).to_string() + "\n")

print("\nsaved plots to analysis/preview/")
