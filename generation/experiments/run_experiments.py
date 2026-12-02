"""Experiments to improve the explanation generator.

Every choice here is made on validation data. The test set is only used once, at the end, for the final setup.

    python experiments/run_experiments.py decode --name NAME --model DIR [--gen '{"length_penalty": 1.5}']
    python experiments/run_experiments.py train  --name NAME --lr 3e-4 [--label-smoothing 0.1] [--epochs 3]
    python experiments/run_experiments.py table
    python experiments/run_experiments.py compare --a NAME_A --b NAME_B

Outputs go to outputs/experiments/ and trained models to runs/exp_NAME/.
"""
import argparse
import csv
import gc
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import explain_lib as E  # noqa: E402
from pubhealth_common import format_input, norm_key  # noqa: E402

# Works in my project folder and in the team repo (code in generation/, outputs in the git-ignored outputs/).
TEAM_REPO = ROOT.name == "generation"
PROJECT = ROOT.parent if TEAM_REPO else ROOT
DATA = PROJECT / "data" / "prepared"
OUT = PROJECT / "outputs" / ("generation/experiments" if TEAM_REPO else "experiments")
PRED = OUT / "predictions"
RUNS = PROJECT / "outputs" / "generation_runs" if TEAM_REPO else PROJECT / "runs"


def read_split(split):
    return E.read_jsonl(DATA / f"{split}.jsonl")


def valsub_ids():
    # The same 300 validation claims used to choose the repetition fix (random.Random(42)).
    val = read_split("validation")
    return set(random.Random(42).sample([r["claim_id"] for r in val], 300))


def cap_gpu_memory(fraction=None):
    # On Windows the driver quietly moves GPU memory overflow into system RAM, which makes beam search ~9x slower.
    # Capping PyTorch at the free memory turns that into a normal out-of-memory error instead.
    import torch
    free, total = torch.cuda.mem_get_info()
    f = fraction or max(0.5, min(0.95, (free - 2**29) / total))
    torch.cuda.set_per_process_memory_fraction(f)
    return f, free / 2**30


# --------------------------------------------------------------------------------------------------
# Generation + scoring on validation (or test, at the very end)
# --------------------------------------------------------------------------------------------------
def evidence_for(rows, mode):
    # "real": the claim's own evidence. "shuffled": evidence from a different claim in the same set (fixed shuffle),
    # to see how much the model actually uses the evidence. "none": no evidence sentences at all.
    real = [[e["text"] for e in r["known_article_evidence"]] for r in rows]
    if mode == "real":
        return real
    if mode == "none":
        return [[] for _ in rows]
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)
    donor = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}   # nobody gets their own evidence
    return [real[donor[i]] for i in range(len(rows))]


def build_prompt(claim, evidence, style):
    # "default" is the frozen prompt the model was trained with. The other two are only for the zero-shot
    # original Flan-T5, to see whether a different instruction would have given it a better start.
    ev = " ".join(evidence)
    if style == "default":
        return format_input(claim, evidence)
    if style == "no_instruction":
        return f"Claim: {claim}\nEvidence: {ev}\nExplanation:"
    if style == "summarize":
        return f"Summarize what the evidence says about the claim.\n\nClaim: {claim}\n\nEvidence: {ev}"
    raise ValueError(style)


def decode(name, model, split="validation", subset="valsub300", gen=None, revision=None, batch=4,
           evidence="real", prompt="default"):
    out = PRED / f"{name}.jsonl"
    if out.exists():
        print(f"{name}: already done")
        return
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    frac, free = cap_gpu_memory()
    rows = read_split(split)
    if subset == "valsub300":
        ids = valsub_ids()
        rows = [r for r in rows if r["claim_id"] in ids]
    evid = evidence_for(rows, evidence)
    prompts = [build_prompt(r["claim"], ev, prompt) for r, ev in zip(rows, evid)]
    gk = {**E.GEN_KWARGS, **(gen or {})}
    kw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(str(model), use_fast=True, **kw)
    assert tok.truncation_side == "right"
    m = AutoModelForSeq2SeqLM.from_pretrained(str(model), **kw).cuda().eval()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    texts, ntok, capped, info = E.generate(m, tok, prompts, batch_size=batch, gen_kwargs=gk, desc=name,
                                           log_path=OUT / "logs" / f"{name}.log")
    del m
    gc.collect()
    torch.cuda.empty_cache()
    scored, micro, binfo = E.score_condition(rows, texts, device="cuda")
    preds = [{"claim_id": r["claim_id"], "label": r["label"], "generated_explanation": t, "reference": r["explanation"],
              "generated_tokens": n, "length_capped": c, **s}
             for r, t, n, c, s in zip(rows, texts, ntok, capped, scored)]
    E.write_jsonl(out, preds)
    E.write_json(PRED / f"{name}.info.json",
                 {"name": name, "model": str(model), "revision": revision, "split": split, "subset": subset,
                  "evidence": evidence, "prompt": prompt, "gen_kwargs": gk, "generation": info, "rouge_micro": micro, "bertscore": binfo,
                  "gpu_memory_fraction": frac, "gpu_free_gib_at_start": free})
    print(json.dumps(summary(name), indent=1))


def summary(name):
    preds = E.read_jsonl(PRED / f"{name}.jsonl")
    info = json.loads((PRED / f"{name}.info.json").read_text(encoding="utf-8"))
    s = {"name": name, "split": info["split"], "subset": info["subset"], "n": len(preds),
         "model": Path(info["model"]).name if Path(info["model"]).exists() else info["model"],
         "decoding": json.dumps({k: v for k, v in info["gen_kwargs"].items() if E.GEN_KWARGS.get(k) != v})}
    for m in E.METRICS:
        for p in ("precision", "recall", "f1"):
            s[f"{m}_{p}"] = round(100 * float(np.mean([x[f"{m}_{p}"] for x in preds])), 2)
    s["length_capped"] = sum(x["length_capped"] for x in preds)
    s["median_tokens"] = float(np.median([x["generated_tokens"] for x in preds]))
    s["seconds"] = round(info["generation"]["seconds"])
    return s


def table():
    rows = [summary(p.name[:-len(".info.json")]) for p in sorted(PRED.glob("*.info.json"), key=lambda p: p.stat().st_mtime)]
    if not rows:
        return
    with open(OUT / "experiment_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = ["name", "subset", "n", "bertscore_precision", "bertscore_recall", "bertscore_f1", "rouge1_f1", "rouge2_f1",
            "rougeL_f1", "length_capped", "median_tokens", "seconds"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))


def compare(a, b):
    split = json.loads((PRED / f"{a}.info.json").read_text(encoding="utf-8"))["split"]
    groups = {r["claim_id"]: norm_key(r["main_text"]) for r in read_split(split)}
    res = E.paired_comparison(E.read_jsonl(PRED / f"{a}.jsonl"), E.read_jsonl(PRED / f"{b}.jsonl"), groups)
    out = [{"a": a, "b": b, **r} for r in res]
    path = OUT / "paired_comparisons.csv"
    old = list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []
    old = [r for r in old if not (r["a"] == a and r["b"] == b)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(old + out)
    for r in out:
        if r["part"] == "f1":
            print(f"{b} - {a}  {r['metric']:9s} {100 * r['mean_change_b_minus_a']:+.2f} "
                  f"({100 * r['ci95_low']:+.2f}, {100 * r['ci95_high']:+.2f})  better on {100 * r['share_improved']:.0f}%")


# --------------------------------------------------------------------------------------------------
# Training variants: same recipe as the main run, one setting changed at a time
# --------------------------------------------------------------------------------------------------
def train(name, lr=5e-5, label_smoothing=0.0, epochs=3, warmup=0.05, seed=42):
    rec_path = OUT / "training" / f"{name}.json"
    if rec_path.exists():
        print(f"{name}: already trained")
        return
    import torch
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    # Same batch layout as the main run (2 x 8). Allow most of the card: a little overflow into RAM is only slower.
    frac, free = cap_gpu_memory(0.95)
    run_dir = RUNS / f"exp_{name}"
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(E.MODEL_NAME, revision=E.MODEL_REVISION, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(E.MODEL_NAME, revision=E.MODEL_REVISION)
    model.config.use_cache = False
    train_ds, val_ds = E.Seq2SeqRows(read_split("train"), tok), E.Seq2SeqRows(read_split("validation"), tok)
    collator = DataCollatorForSeq2Seq(tok, model=model, padding=True, label_pad_token_id=-100)
    args = Seq2SeqTrainingArguments(
        output_dir=str(run_dir), num_train_epochs=epochs, per_device_train_batch_size=2, gradient_accumulation_steps=8,
        per_device_eval_batch_size=2, learning_rate=lr, optim="adamw_torch", weight_decay=0.01,
        lr_scheduler_type="linear", warmup_ratio=warmup, max_grad_norm=1.0, gradient_checkpointing=True,
        bf16=torch.cuda.is_bf16_supported(including_emulation=False), fp16=False, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=None, save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, prediction_loss_only=True, logging_steps=25,
        label_smoothing_factor=label_smoothing, seed=seed, data_seed=seed, report_to="none")
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                             data_collator=collator, processing_class=tok,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=1, early_stopping_threshold=0.0)])
    t0 = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t0
    st = trainer.state
    evals = [{"epoch": round(h["epoch"]), "step": h["step"], "eval_loss": h["eval_loss"],
              "checkpoint": str(run_dir / f"checkpoint-{h['step']}")} for h in st.log_history if "eval_loss" in h]
    trainer.model.config.use_cache = True
    trainer.save_model(str(run_dir / "selected_model"))
    tok.save_pretrained(str(run_dir / "selected_model"))
    rec = {"name": name, "learning_rate": lr, "label_smoothing": label_smoothing, "max_epochs": epochs, "seed": seed,
           "warmup_ratio": warmup, "epochs": evals, "best_checkpoint": st.best_model_checkpoint,
           "best_eval_loss": st.best_metric, "wall_seconds": wall, "gpu_memory_fraction": frac,
           "gpu_free_gib_at_start": free, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
           "log_history": st.log_history}
    E.write_json(rec_path, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "log_history"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--name", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--revision")
    d.add_argument("--split", default="validation")
    d.add_argument("--subset", default="valsub300", choices=["valsub300", "all"])
    d.add_argument("--gen", default="{}")
    d.add_argument("--batch", type=int, default=4)
    d.add_argument("--evidence", default="real", choices=["real", "shuffled", "none"])
    d.add_argument("--prompt", default="default", choices=["default", "no_instruction", "summarize"])
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--seed", type=int, default=42)
    sub.add_parser("table")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    a = ap.parse_args()
    if a.cmd == "decode":
        decode(a.name, a.model, a.split, a.subset, json.loads(a.gen), a.revision, a.batch, a.evidence, a.prompt)
    elif a.cmd == "train":
        train(a.name, a.lr, a.label_smoothing, a.epochs, seed=a.seed)
    elif a.cmd == "table":
        table()
    else:
        compare(a.a, a.b)


if __name__ == "__main__":
    main()
