"""Paper figures (v2): tie-free accuracy. Fig 3 (index) unchanged."""
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lib import ROOT
C = {"blue": "#2a78d6", "orange": "#d9622b", "gray": "#9a9994", "ink": "#111111", "ink2": "#4a4946"}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Serif", "axes.edgecolor": "#bdbcb7", "axes.labelcolor": C["ink2"],
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300,
    "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "savefig.bbox": "tight"})
OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
NAMES = {"Per-option BM25 score": "Per-option BM25 scoring", "1024-token chunks K=3": "1,024-token chunks, K=3",
 "256-token chunks K=10": "256-token chunks, K=10", "K=20 + compression 0.8": "Compression τ=0.8 (K=20)",
 "BM25 q+opts score-weighted": "BM25 q+opts, score-weighted", "BM25 q+opts": "BM25, question + options",
 "Hybrid RRF BM25+LSA": "Hybrid BM25+LSA (RRF)", "BM25 MetaMap+opts": "BM25, MetaMap + options",
 "Per-option retrieval + reader": "Per-option retrieval + reader", "LSA q+opts": "LSA, question + options",
 "Multi-query RRF": "Multi-query fusion (RRF)", "Longest option": "Longest option", "BM25 q only": "BM25, question only",
 "Random guess": "Random guess", "Random-context control": "Random-context control", "Corpus-frequency prior": "Corpus-frequency prior"}
OPTS = {"Per-option BM25 score", "1024-token chunks K=3", "256-token chunks K=10", "K=20 + compression 0.8", "BM25 q+opts score-weighted",
        "BM25 q+opts", "Hybrid RRF BM25+LSA", "BM25 MetaMap+opts", "Per-option retrieval + reader", "LSA q+opts", "Multi-query RRF"}
t = pd.read_csv(f"{ROOT}/results/tieaware_test.csv").sort_values("exp_acc")
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for i, r in enumerate(t.itertuples()):
    lo, hi = [float(x) for x in r.exp_ci.strip("[]").split(",")]
    col = C["blue"] if r.config in OPTS else C["gray"]
    ax.plot([lo * 100, hi * 100], [i, i], color=col, lw=2, alpha=0.6, solid_capstyle="round")
    ax.plot(r.exp_acc * 100, i, "o", color=col, ms=5.5, mec="white", mew=1)
    ax.text(hi * 100 + 0.3, i, f"{r.exp_acc*100:.1f}", va="center", fontsize=7.2, color=C["ink2"])
ctrl = t[t.config == "Random-context control"].exp_acc.iloc[0] * 100
ax.axvline(ctrl, color=C["ink2"], lw=0.8, ls="--"); ax.text(ctrl + 0.15, -0.9, "random-context control", fontsize=7, color=C["ink2"])
ax.set_yticks(range(len(t))); ax.set_yticklabels([NAMES[c] for c in t.config], fontsize=7.6); ax.grid(axis="y", visible=False)
ax.set_ylim(-1.3, len(t) - 0.4); ax.set_xlabel("Test accuracy, % (tie-free; n = 1,273; 95% bootstrap CI)")
fig.savefig(f"{OUT}/fig1_test_accuracy.png"); plt.close(fig)
e = pd.read_csv(f"{ROOT}/results/e3_answer_test.csv")
k = e[e.config.str.match(r"c512 \| bm25:q\+opts \| K=\d+$")].sort_values("ctx_words")
c = e[e.family == "compression"].sort_values("tau", ascending=False)
fig, ax = plt.subplots(figsize=(5.6, 3.3))
ax.plot(k.ctx_words, k.exp_acc * 100, "-o", color=C["blue"], lw=1.8, ms=5.5, mec="white", mew=1, label="Top-K (K = 1…20)")
ax.plot(c.ctx_words, c.exp_acc * 100, "--s", color=C["orange"], lw=1.8, ms=5.5, mec="white", mew=1, label="K = 20 + compression (τ = 0…0.9)")
for r in k.itertuples(): ax.annotate(f"K={int(r.K)}", (r.ctx_words, r.exp_acc * 100), xytext=(4, -11), textcoords="offset points", fontsize=7, color=C["ink2"])
for r in c.itertuples():
    off = {0.7: (4, 5), 0.8: (-6, -13), 0.9: (-8, 7)}
    if r.tau in off: ax.annotate(f"τ={r.tau}", (r.ctx_words, r.exp_acc * 100), xytext=off[r.tau], textcoords="offset points", fontsize=7, color=C["orange"])
rc = e[e.config == "c512 | random-context | K=5"].exp_acc.iloc[0] * 100
ax.axhline(rc, color=C["gray"], lw=1, ls=":"); ax.text(380, rc + 0.2, "random-context control", fontsize=7, color=C["ink2"])
ax.set_xscale("log"); ax.set_xlabel("Context passed to the selector (words, log scale)"); ax.set_ylabel("Test accuracy, % (tie-free)")
ax.set_xticks([400, 1000, 2000, 4000, 8000]); ax.set_xticklabels(["400", "1,000", "2,000", "4,000", "8,000"]); ax.minorticks_off()
ax.set_ylim(23.5, 35); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.savefig(f"{OUT}/fig2_context_budget.png"); plt.close(fig)
print("ok")
