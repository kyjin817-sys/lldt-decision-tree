"""논문 결과 그림 3.

그림 3 (RQ1): 데이터셋별 CART Macro-F1 vs LLDT − CART 차이 (탐색 조건, 이진/다중 클래스 구분)
(이전 그림은 공개 저장소에 포함하지 않음)

사용: python scripts/fig_results.py <DB 폴더> [출력 폴더]
DB 폴더에는 exp_all_search_ind_a∼f.sqlite가 있어야 한다.
"""
import glob
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DB_DIR = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/analysis/figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic", "DejaVu Sans"],
    "axes.unicode_minus": True, "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
GREEN, ORANGE, GRAY, RED = "#2F6B45", "#D9822B", "#8A958F", "#A23B3B"


def f1(db):
    q = """select r.dataset, r.model, r.seed, r.fold, m.value f1 from model_runs r join metrics m using(run_id)
           where m.split='test' and m.metric='macro_f1' and m.scenario='clean' and r.status='done'"""
    return pd.read_sql(q, sqlite3.connect(db))


dbs = sorted(glob.glob(os.path.join(DB_DIR, "exp_all_search_ind_?.sqlite")))
assert len(dbs) == 6, dbs
f = pd.concat([f1(d) for d in dbs])
P = f.groupby(["dataset", "model"]).f1.mean().unstack()

# ---------------- 그림 3: 데이터셋별 차이 (CART 수준 vs 차이, 이진/다중 클래스) ----------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from aspt_bench.datasets import load_dataset  # noqa: E402

C_UP, C_DN = "#009E73", "#D55E00"
d = (P.lldt - P.cart) * 100
base = P.cart * 100
ncls = pd.Series({ds: load_dataset(ds).n_classes for ds in d.index})
w, l = int((d > 0).sum()), int((d < 0).sum())
fig, ax = plt.subplots(figsize=(3.4, 2.35))
for multi, mk in [(False, "o"), (True, "^")]:
    sel = (ncls > 2) == multi
    ax.scatter(base[sel], d[sel], marker=mk, s=16, linewidths=0,
               c=[C_UP if v > 0 else C_DN for v in d[sel]], zorder=3)
ax.axhline(0, color="black", lw=0.6)
ax.axhline(d.mean(), color="#555", lw=0.8, ls="--")
ax.text(0.98, 0.97, f"LLDT가 높음  {w}/26", transform=ax.transAxes, ha="right", va="top",
        color=C_UP, fontweight="bold", fontsize=7)
ax.text(0.98, 0.87, f"CART가 높음  {l}/26", transform=ax.transAxes, ha="right", va="top",
        color=C_DN, fontweight="bold", fontsize=7)
ax.text(0.98, 0.77, f"평균 차이 {d.mean():+.2f}%p (점선)", transform=ax.transAxes, ha="right", va="top",
        color="#555", fontsize=6.5)
ax.set_xlabel("CART의 Macro-F1 (%)")
ax.set_ylabel("LLDT − CART (%p)")
ax.set_ylim(d.min() - 0.6, d.max() + 1.6)
ax.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], marker=m, ls="", color="#666", markersize=4.5, label=t)
     for m, t in [("o", f"이진 분류 ({int((ncls == 2).sum())}종)"), ("^", f"다중 클래스 ({int((ncls > 2).sum())}종)")]]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.5)
fig.savefig(os.path.join(OUT, "fig3_rq1_by_dataset.png"))
plt.close(fig)

print("saved to", OUT)
