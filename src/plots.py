"""Biểu đồ dùng chung, bảng màu an toàn cho người mù màu."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn import metrics as sk

from .config import FIGURES

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # thang có thứ tự, một sắc


def set_style():
    sns.set_theme(style="white", palette=COLORS, rc={
        "figure.dpi": 90, "savefig.dpi": 130, "figure.constrained_layout.use": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10,
        "lines.linewidth": 2, "legend.frameon": False, "patch.edgecolor": "white"})


def save(name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / f"{name}.png")
    plt.show()


def loss_curve(hist, title, ylabel="Loss", name=None, log=False):
    """hist: list hoặc dict {nhãn: list}."""
    hist = hist if isinstance(hist, dict) else {None: hist}
    _, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, h in hist.items():
        ax.plot(np.arange(1, len(h) + 1), h, label=k)
    ax.set(title=title, xlabel="Vòng lặp", ylabel=ylabel)
    if log:
        ax.set_xscale("log")
    if None not in hist:
        ax.legend()
    if name:
        save(name)


def regression_plots(y, pred, title, name):
    _, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(y, pred, s=8, alpha=0.3, linewidths=0)
    ax[0].plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax[0].set(title=f"{title}: thực tế và dự đoán", xlabel="Điểm thực tế", ylabel="Điểm dự đoán", xlim=(0, 100), ylim=(0, 105))
    ax[1].scatter(pred, y - pred, s=8, alpha=0.3, linewidths=0)
    ax[1].axhline(0, color=MUTED, lw=1, ls="--")
    ax[1].set(title="Phần dư theo dự đoán", xlabel="Điểm dự đoán", ylabel="Thực tế − dự đoán")
    save(name)


def confusion(y, pred, labels, title, ax):
    cm = sk.confusion_matrix(y, pred, labels=range(len(labels)))
    share = cm / cm.sum(1, keepdims=True).clip(min=1)
    ann = np.array([[f"{c}\n{p:.0%}" for c, p in zip(a, b)] for a, b in zip(cm, share)])
    sns.heatmap(share, annot=ann, fmt="", cmap=SEQ, vmin=0, vmax=1, cbar=False, ax=ax, linewidths=2,
                linecolor="white", xticklabels=labels, yticklabels=labels)
    ax.set(title=title, xlabel="Dự đoán", ylabel="Thực tế")


def classification_plots(y, pred, score, labels, title, name):
    """Ma trận nhầm lẫn + ROC + PR. Nhiều lớp: mỗi lớp một đường One-vs-Rest."""
    _, ax = plt.subplots(1, 3, figsize=(14, 4))
    confusion(y, pred, labels, title, ax[0])
    score = np.asarray(score, float)
    if len(labels) == 2:
        curves = [(labels[1], y == 1, score if score.ndim == 1 else score[:, 1])]
    else:
        curves = [(lab, y == k, score[:, k]) for k, lab in enumerate(labels)]
    for lab, t, s in curves:
        fpr, tpr, _ = sk.roc_curve(t, s)
        pre, rec, _ = sk.precision_recall_curve(t, s)
        ax[1].plot(fpr, tpr, label=f"{lab} (AUC {sk.auc(fpr, tpr):.3f})")
        ax[2].plot(rec, pre, label=f"{lab} (AP {sk.average_precision_score(t, s):.3f}, nền {t.mean():.2f})")
    ax[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax[1].set(title="ROC", xlabel="Tỉ lệ dương tính giả", ylabel="Tỉ lệ dương tính thật")
    ax[2].set(title="Precision–Recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    ax[1].legend(fontsize=8, loc="lower right")
    ax[2].legend(fontsize=8, loc="best")
    save(name)


def tuning_curve(table, x, title, ylabel, name, log=False, group=None):
    """Đường Train / CV / Validation theo một siêu tham số."""
    _, ax = plt.subplots(figsize=(6.5, 3.8))
    for col, lab, c in [("train", "Train", COLORS[0]), ("cv_mean", "5-fold CV", COLORS[1]), ("val", "Validation", COLORS[2])]:
        ax.plot(table[x].astype(str) if not log else table[x], table[col], marker="o", ms=5, label=lab, color=c)
    if log:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=x, ylabel=ylabel)
    ax.legend()
    save(name)
