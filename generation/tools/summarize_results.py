"""Print markdown tables for RUN_REPORT.md directly from the files the notebook wrote."""
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

_ROOT = Path(__file__).resolve().parents[1]   # in the team repo: generation/, outputs in <repo>/outputs/generation
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           (_ROOT.parent / "outputs" / "generation" if _ROOT.name == "generation" else _ROOT / "outputs"))


def j(p):
    return json.loads((OUT / p).read_text(encoding="utf-8"))


def pct(x):
    return "n/a" if x in (None, "", "nan") else f"{100 * float(x):.2f}"


env, train, smoke = j("logs/environment.json"), j("logs/training_record.json"), j("logs/smoke_check.json")
print("## Environment\n")
for k in ("gpu", "gpu_total_memory_gib", "bf16_native", "python", "torch", "cuda", "transformers", "tokenizers",
          "accelerate", "sentencepiece", "scikit-learn", "bert-score", "rouge-score", "numpy", "pin_deviations"):
    print(f"- {k}: {env.get(k)}")

print("\n## Smoke check\n")
for k in ("status", "batch_settings", "worst_case_batches", "worst_case_peak_mem_gib", "one_update_train_loss",
          "parameters_changed", "one_update_peak_mem_gib", "oom_fallbacks"):
    print(f"- {k}: {smoke.get(k)}")
print(f"- one_generation: {smoke['one_generation']}")

print("\n## Training\n")
for k in ("parameters_total", "parameters_trainable", "batch_settings", "effective_batch", "bf16", "epochs_completed",
          "max_epochs", "stopped_early", "global_steps", "best_epoch", "best_eval_loss", "best_checkpoint",
          "resumed_from", "wall_seconds_trainer_train", "train_runtime_reported"):
    print(f"- {k}: {train.get(k)}")
print("\n| Epoch | Step | Validation loss | Mean logged train loss | Train s | Eval s | Save s | Peak GiB |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for e in train["epochs"]:
    f = lambda v, d=1: "n/a" if v is None else f"{v:.{d}f}"
    print(f"| {e['epoch']} | {e['step']} | {e['eval_loss']:.4f} | {f(e['mean_logged_train_loss_this_epoch'], 4)} | "
          f"{f(e['train_seconds'])} | {f(e['eval_seconds'])} | {f(e['save_seconds'])} | {f(e['peak_mem_gib'], 2)} |")

print("\n## Generation\n")
print("| Condition | n | seconds | ex/s | tok/s | median tok | max tok | blank | length-capped | batch | OOM splits |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted((OUT / "predictions").glob("*.generation.json")):
    g = json.loads(p.read_text(encoding="utf-8"))
    print(f"| {g['condition']} | {g['n']} | {g['seconds']:.0f} | {g['examples_per_second']:.2f} | {g['tokens_per_second']:.0f} | "
          f"{g['generated_token_median']:.0f} | {g['generated_token_max']} | {g['blank_outputs']} | "
          f"{g['length_capped_outputs']} | {g['batch_size']} | {g.get('oom_batch_splits')} |")

rows = list(csv.DictReader(open(OUT / "results/aggregate_scores.csv", encoding="utf-8")))
print("\n## Scores (percent; precision / recall / F1)\n")
for agg in ("macro_over_claims (= support_weighted_over_labels)", "macro_across_gold_labels", "corpus_micro"):
    sel = [r for r in rows if r["aggregation"] == agg]
    if not sel:
        continue
    print(f"\n### {agg}\n\n| Condition | Metric | n | P | R | F1 |\n|---|---|---:|---:|---:|---:|")
    for r in sel:
        print(f"| {r['condition']} | {r['metric']} | {r['n']} | {pct(r['precision'])} | {pct(r['recall'])} | {pct(r['f1'])} |")
print("\n### by_gold_label (F1 only)\n\n| Condition | Metric | true | false | mixture | unproven |\n|---|---|---:|---:|---:|---:|")
conds = sorted({r["condition"] for r in rows})
for c in conds:
    for m in ("bertscore", "rouge1", "rouge2", "rougeL"):
        sel = {r["gold_label"]: r for r in rows if r["condition"] == c and r["metric"] == m and r["aggregation"] == "by_gold_label"}
        print(f"| {c} | {m} | " + " | ".join(f"{pct(sel[l]['f1'])} (n={sel[l]['n']})" for l in ("true", "false", "mixture", "unproven")) + " |")

print("\n## Paired comparisons (F1, percentage points, 95% article-group bootstrap CI)\n")
print("| Comparison | Metric | pairs | A | B | B−A | CI low | CI high | share improved |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
for r in csv.DictReader(open(OUT / "results/paired_comparisons.csv", encoding="utf-8")):
    if r["part"] != "f1":
        continue
    print(f"| {r['comparison']} | {r['metric']} | {r['n_pairs']} | {pct(r['mean_a'])} | {pct(r['mean_b'])} | "
          f"{pct(r['mean_change_b_minus_a'])} | {pct(r['ci95_low'])} | {pct(r['ci95_high'])} | {pct(r['share_improved'])} |")

print("\n## Scorer\n")
for k, v in j("results/scorer_settings.json").items():
    print(f"- {k}: {v}")
print("\n## Copy / support diagnostics\n")
for k, v in j("results/copy_and_support_diagnostics.json").items():
    print(f"- {k}: {v}")
print("\n## Retrieval condition\n")
print({k: v for k, v in j("results/retrieval_condition_status.json").items() if k != "missing_ids"})
