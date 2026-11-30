"""Chart for the runs on Ahnaf's evidence: overall BERTScore F1 per evidence source, and the correct/wrong article split."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parents[1]   # in the team repo: generation/, outputs in <repo>/outputs/generation
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           (_ROOT.parent / "outputs" / "generation" if _ROOT.name == "generation" else _ROOT / "outputs"))
RES = OUT / "results"
INK, MUTED, GRID = "#1b1b1b", "#555555", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

rows = list(csv.DictReader(open(RES / "aggregate_scores.csv", encoding="utf-8")))


def bs(cond):
    return next(100 * float(r["f1"]) for r in rows if r["condition"] == cond and r["metric"] == "bertscore"
                and r["aggregation"].startswith("macro_over"))


split = {r["retriever_result"]: r for r in csv.DictReader(open(RES / "retrieval_correct_vs_wrong_article.csv",
                                                                encoding="utf-8"))}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})

# Left: overall BERTScore F1 for each evidence source, original vs fine-tuned model (dot plot, zoomed axis)
sources = [("My selector,\ncorrect article", "known"), ("Ahnaf's sentences,\ncorrect article", "gold_article"),
           ("Ahnaf's sentences,\nretrieved article", "retrieved")]
for j, (model, col, label) in enumerate([("pretrained", "#9a9994", "Original Flan-T5"), ("finetuned", BLUE, "Fine-tuned")]):
    for i, (_, key) in enumerate(sources):
        v = bs(f"test_{model}_{key}_fix")
        y = i + (j - 0.5) * 0.2
        a1.scatter(v, y, s=55, color=col, zorder=3, edgecolors="white", linewidths=1.5, label=label if i == 0 else None)
        a1.annotate(f"{v:.2f}", (v, y), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK)
a1.set_yticks(range(len(sources)), [n for n, _ in sources])
a1.invert_yaxis()
a1.set_xlim(86.8, 88.9)
a1.grid(axis="x", color=GRID, lw=0.8)
a1.set_title("BERTScore F1, all 1,225 test claims (with fix)", loc="left", color=INK, fontsize=9.5)
a1.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

# Right: retrieved vs correct-article evidence, split by whether the retriever found the right article
parts = [("correct article", "Retriever found the\ncorrect article"), ("wrong article", "Retriever picked a\nwrong article")]
w = 0.16
for j, (key, col, label) in enumerate([("retrieved", ORANGE, "Ahnaf retrieved article"),
                                       ("gold_article", AQUA, "Ahnaf correct article")]):
    for i, (part, _) in enumerate(parts):
        v = 100 * float(split[part][f"bertscore_f1_{key}"])
        y = i + (j - 0.5) * (w + 0.04)
        a2.scatter(v, y, s=55, color=col, zorder=3, edgecolors="white", linewidths=1.5, label=label if i == 0 else None)
        a2.annotate(f"{v:.2f}", (v, y), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK)
a2.set_yticks(range(len(parts)), [f"{lab}\n(n={split[p]['claims']})" for p, lab in parts])
a2.invert_yaxis()
a2.set_xlim(86.8, 88.9)
a2.grid(axis="x", color=GRID, lw=0.8)
a2.set_title("Where the retriever's mistakes cost", loc="left", color=INK, fontsize=9.5)
a2.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.tight_layout()
fig.savefig(RES / "retrieval_comparison.png", dpi=200)
print("wrote", RES / "retrieval_comparison.png")
