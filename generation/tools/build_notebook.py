"""Builds notebooks/uzair_flant5_explanations.ipynb from the cell sources below."""
from pathlib import Path

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Explaining public health fact-checks with Flan-T5

Uzair Dastagir Mohammed. This is my part of the team project on explainable fact-checking of public health
claims: the explanation generator.

The notebook fine-tunes `google/flan-t5-base` (revision `7bcac572…`) to write the journalist's explanation for a
claim from up to three evidence sentences, then compares the generated explanations with the real ones. The
retriever (Ahnaf) and the veracity classifier (Evandro) are separate parts of the project and aren't in here. I only
use the archive's label to stratify the split and to break the scores down by label.

| Step | What it does |
|---|---|
| 0 | Setup: paths, library versions, pinned installs on Colab |
| 1 | Data: run `prepare_pubhealth.py` and check the counts |
| 2 | The prompt, and how many tokens the inputs and targets take |
| 3 | Smoke check before the real run |
| 4 | Training (up to 3 epochs, early stopping) |
| 5 | Generating explanations with the original and the fine-tuned model |
| 5b | Fixing the repetition problem, chosen on validation data |
| 6 | BERTScore and ROUGE, paired comparisons |
| 7 | Three examples side by side |
| 8 | The `generate_explanation` function |
| 9 | Run record |

To run it on Colab, copy the project folder (`prepare_pubhealth.py`, `pubhealth_common.py`, `explain_lib.py` and
`data/raw/PUBHEALTH.zip`) to `MyDrive/uzair_pubhealth`, pick a GPU runtime and run all. Locally, open it from the
project folder or from `notebooks/`. Each step skips itself if its output already exists, so an interrupted run
carries on where it stopped. `UZAIR_PIPELINE_TEST=1` runs everything on a handful of examples to check the code
works; those numbers mean nothing.
""")

code(r"""
import os, sys, json, time, platform, subprocess, shutil, gc, math
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
PIPELINE_TEST = os.environ.get("UZAIR_PIPELINE_TEST", "0") == "1"
PINS = ["transformers==4.57.1", "tokenizers==0.22.2", "accelerate==1.11.0", "sentencepiece==0.2.1",
        "scikit-learn==1.8.0", "bert-score==0.3.13", "rouge-score==0.1.2"]

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
    PROJECT_DIR = Path(os.environ.get("UZAIR_PROJECT_DIR", "/content/drive/MyDrive/uzair_pubhealth"))
    RUN_DIR = Path("/content/uzair_flant5_run")          # fast local disk for checkpoints
else:
    here = Path.cwd()
    PROJECT_DIR = Path(os.environ.get("UZAIR_PROJECT_DIR",
                                      here.parent if here.name in ("notebooks", "generation") else here))
    RUN_DIR = None

# Two layouts work: my own project folder, or the team repository, where this code lives in generation/,
# outputs go to the git-ignored outputs/ folder, the split comes from shared/splits/ and Ahnaf's evidence
# from retrieval/evidence/.
TEAM_REPO = (PROJECT_DIR / "generation" / "explain_lib.py").exists() and (PROJECT_DIR / "shared" / "splits").exists()
CODE_DIR = PROJECT_DIR / "generation" if TEAM_REPO else PROJECT_DIR
if RUN_DIR is None:
    RUN_DIR = (PROJECT_DIR / "outputs" / "generation_runs" if TEAM_REPO else PROJECT_DIR / "runs") / "uzair_flant5_run"
TEAM_MANIFEST = PROJECT_DIR / "shared" / "splits" / "split_manifest.jsonl" if TEAM_REPO else None
EVIDENCE_DIR = PROJECT_DIR / "retrieval" / "evidence" if TEAM_REPO else PROJECT_DIR / "data" / "upstream"

suffix = "_pipeline_test" if PIPELINE_TEST else ""
RUN_DIR = RUN_DIR.with_name(RUN_DIR.name + suffix)
SMOKE_DIR = RUN_DIR.with_name(RUN_DIR.name + "_smoke")
OUT_DIR = PROJECT_DIR / "outputs" / ("generation" + suffix) if TEAM_REPO else PROJECT_DIR / ("outputs" + suffix)
DATA_DIR = PROJECT_DIR / "data" / "prepared"
SELECTED_DIR = RUN_DIR / "selected_model"
PERSIST_MODEL_DIR = PROJECT_DIR / "models" / ("uzair_flant5_selected" + suffix)   # Drive copy on Colab
RETRIEVED_PATH = Path(os.environ.get("UZAIR_RETRIEVED_EVIDENCE", EVIDENCE_DIR /
                                     ("retrieved_test.jsonl" if TEAM_REPO else "ahnaf_retrieved_test.jsonl")))
GOLD_ARTICLE_PATH = Path(os.environ.get("UZAIR_GOLD_ARTICLE_EVIDENCE", EVIDENCE_DIR /
                                        ("gold_article_test.jsonl" if TEAM_REPO else "ahnaf_gold_article_test.jsonl")))
for d in (OUT_DIR, OUT_DIR / "predictions", OUT_DIR / "results", OUT_DIR / "logs", RUN_DIR):
    d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))
print(f"IN_COLAB={IN_COLAB} PIPELINE_TEST={PIPELINE_TEST} TEAM_REPO={TEAM_REPO}\nPROJECT_DIR={PROJECT_DIR}\n"
      f"RUN_DIR={RUN_DIR}\nOUT_DIR={OUT_DIR}")
""")

code(r"""
import numpy as np, torch, transformers, tokenizers, accelerate, sentencepiece, sklearn, bert_score, rouge_score
import importlib.metadata as ilm
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, EarlyStoppingCallback, TrainerCallback, set_seed)
import explain_lib as E
from pubhealth_common import format_input, norm_key, SELECTOR_DESCRIPTION

assert torch.cuda.is_available(), "Select a GPU runtime in Colab."
# Cap PyTorch's caching allocator at the memory that is actually free. On Windows (WDDM) the driver otherwise backs
# allocations beyond physical VRAM with system RAM instead of raising OOM, which made beam search ~9x slower here.
_free, _total = torch.cuda.mem_get_info()
CUDA_MEM_FRACTION = float(os.environ.get("UZAIR_CUDA_MEM_FRACTION", 0)) or max(0.5, min(0.95, (_free - 2**29) / _total))
torch.cuda.set_per_process_memory_fraction(CUDA_MEM_FRACTION)
def _v(p):
    try: return ilm.version(p)
    except Exception: return None
ENV = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
       "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
       "gpu": torch.cuda.get_device_name(0),
       "gpu_total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
       "bf16_native": torch.cuda.is_bf16_supported(including_emulation=False),
       "gpu_free_memory_gib_at_start": round(_free / 2**30, 2), "cuda_memory_fraction_cap": round(CUDA_MEM_FRACTION, 4),
       **{p: _v(p) for p in ["transformers", "tokenizers", "accelerate", "sentencepiece", "scikit-learn",
                             "bert-score", "rouge-score", "numpy"]}}
ENV["pins_requested"] = PINS
ENV["pin_deviations"] = {p.split("==")[0]: ENV.get(p.split("==")[0]) for p in PINS
                         if ENV.get(p.split("==")[0]) != p.split("==")[1]}
print(json.dumps(ENV, indent=1))
E.write_json(OUT_DIR / "logs" / "environment.json", ENV)
""")

md(r"""
## 1. Data

If `data/prepared/` doesn't exist yet, this runs `prepare_pubhealth.py` on the archive. It then checks the result
against the numbers in the spec (8,745 training, 972 validation and 1,225 test claims, with 99 rows excluded) and
makes sure no claim, article or explanation shows up in more than one split.

The test set is the archive's `dev.tsv` after cleaning. Validation is about 10% of `train.tsv`, split so that claims
sharing an article or explanation stay together. The archive's own `test.tsv` isn't used.
""")

code(r"""
REFERENCE_COUNTS = {"train": {"rows": 8745, "true": 4528, "false": 2689, "mixture": 1284, "unproven": 244},
                    "validation": {"rows": 972, "true": 504, "false": 298, "mixture": 143, "unproven": 27},
                    "test": {"rows": 1225, "true": 636, "false": 382, "mixture": 166, "unproven": 41}}
REFERENCE_EXCLUSIONS = {"unresolved_tsv_record": 11, "duplicate_group_conflict": 4,
                        "reviewed_claim_article_mismatch": 1, "holdout_overlap": 83}
needed = ["train.jsonl", "validation.jsonl", "test.jsonl", "split_manifest.jsonl", "excluded_rows.jsonl", "data_audit.json"]
if not all((DATA_DIR / f).exists() for f in needed):
    # In the team repo the split comes from shared/splits/split_manifest.jsonl, so everyone uses the same claims.
    team = ["--team-manifest", str(TEAM_MANIFEST)] if TEAM_MANIFEST else []
    subprocess.check_call([sys.executable, str(CODE_DIR / "prepare_pubhealth.py"),
                           "--zip", str(PROJECT_DIR / "data/raw/PUBHEALTH.zip"), "--out-dir", str(DATA_DIR), *team])
AUDIT = json.loads((DATA_DIR / "data_audit.json").read_text(encoding="utf-8"))
import hashlib
for name, h in AUDIT["output_sha256"].items():     # prepared files unchanged since the audit was written
    assert hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() == h, f"{name} changed since audit"
counts = {s: AUDIT["counts"][s] for s in REFERENCE_COUNTS}
diff = {s: {k: (counts[s][k], v) for k, v in REFERENCE_COUNTS[s].items() if counts[s][k] != v} for s in REFERENCE_COUNTS}
diff = {s: d for s, d in diff.items() if d}
exc = AUDIT["exclusions"]["by_reason"]
exc_diff = {k: (exc.get(k, 0), v) for k, v in REFERENCE_EXCLUSIONS.items() if exc.get(k, 0) != v}
print("counts:", json.dumps(counts))
print("exclusions:", exc)
print("zero pairwise overlap:", AUDIT["checks"]["zero_pairwise_overlap"], "| reviewed 11514 mismatch verified:",
      AUDIT["reviewed_mismatch"]["verified"])
print("split prepared with:", AUDIT["environment"])
print("RECONCILED with reference counts" if not diff and not exc_diff else f"DISCREPANCY: {diff} {exc_diff}")
assert AUDIT["checks"]["zero_pairwise_overlap"] and AUDIT["checks"]["claim_ids_unique"]
SPLIT_MANIFEST_SHA256 = AUDIT["split_manifest_sha256"]
""")

code(r"""
rows = {s: E.read_jsonl(DATA_DIR / f"{s}.jsonl") for s in ("train", "validation", "test")}
if PIPELINE_TEST:   # tiny, label-covering subsets
    def _subset(rs, n):
        by = {l: [r for r in rs if r["label"] == l] for l in E.LABELS}
        out = [x for l in E.LABELS for x in by[l][: max(1, n // 4)]]
        return out[:n]
    rows = {"train": _subset(rows["train"], 48), "validation": _subset(rows["validation"], 16),
            "test": _subset(rows["test"], 24)}
print({s: len(v) for s, v in rows.items()})
""")

md(r"""
## 2. The model input

Every example gets the same prompt: a one-line instruction, the claim, up to three evidence sentences, and
`Explanation:` at the end. The evidence comes from the claim's own article. Each sentence is scored by how many claim
words it shares, divided by the square root of its number of distinct words. Sentences of five words or more are
preferred, and the top three are kept.

Inputs are cut at 512 tokens from the right. The claim comes first and the best sentence second, so whatever gets cut
is the end of the weakest sentence. Targets are capped at 960 tokens. Batches are padded only to their own longest
example.
""")

code(r"""
set_seed(42)
tokenizer = AutoTokenizer.from_pretrained(E.MODEL_NAME, revision=E.MODEL_REVISION, use_fast=True)
assert tokenizer.truncation_side == "right"
print(SELECTOR_DESCRIPTION, "\n")
print(format_input(rows["test"][0]["claim"], rows["test"][0]["known_article_evidence"]), "\n")
TOKEN_REPORT = {s: E.prompt_length_report(v, tokenizer) for s, v in rows.items()}
for s, r in TOKEN_REPORT.items():
    print(f"{s:10s} n={r['n']:5d} input median/p95/p99/max={r['input']['median']:.0f}/{r['input']['p95']:.0f}/"
          f"{r['input']['p99']:.0f}/{r['input']['max']}  >512: {r['inputs_over_512']}   target median/p95/p99/max="
          f"{r['target']['median']:.0f}/{r['target']['p95']:.0f}/{r['target']['p99']:.0f}/{r['target']['max']}  >960: {r['targets_over_960']}")
E.write_json(OUT_DIR / "logs" / "token_coverage_known_article.json", TOKEN_REPORT)
""")

md(r"""
## 3. Smoke check

A quick test on a throwaway copy of the model before the real run. It decodes one example to check the input and
target look right, checks that padded target positions are -100 so the loss ignores them, pushes the two longest
training examples through together to see whether they fit in memory, does one optimizer step with the real
settings, and generates one explanation. If memory runs out it drops to batch size 1 with 16 accumulation steps.
""")

code(r"""
BATCH_SETTINGS = [dict(per_device_train_batch_size=2, gradient_accumulation_steps=8, per_device_eval_batch_size=2),
                  dict(per_device_train_batch_size=1, gradient_accumulation_steps=16, per_device_eval_batch_size=1)]
BF16 = torch.cuda.is_bf16_supported(including_emulation=False)

def base_args(output_dir, batch, **over):
    kw = dict(output_dir=str(output_dir), num_train_epochs=3, **batch, learning_rate=5e-5, optim="adamw_torch",
              weight_decay=0.01, lr_scheduler_type="linear", warmup_ratio=0.05, max_grad_norm=1.0,
              gradient_checkpointing=True, bf16=BF16, fp16=False, eval_strategy="epoch", save_strategy="epoch",
              save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="eval_loss",
              greater_is_better=False, predict_with_generate=False, prediction_loss_only=True, logging_steps=25,
              seed=42, data_seed=42, report_to="none", push_to_hub=False)
    kw.update(over)
    return Seq2SeqTrainingArguments(**kw)

def fresh_model():
    m = AutoModelForSeq2SeqLM.from_pretrained(E.MODEL_NAME, revision=E.MODEL_REVISION)
    m.config.use_cache = False
    return m

def free_cuda():
    gc.collect(); torch.cuda.empty_cache()

smoke_file = OUT_DIR / "logs" / "smoke_check.json"
if smoke_file.exists():
    SMOKE = json.loads(smoke_file.read_text(encoding="utf-8"))
    print("smoke check already passed:", json.dumps(SMOKE, indent=1)[:1500])
else:
    tr = rows["train"]
    full_train = E.read_jsonl(DATA_DIR / "train.jsonl")
    tok_in = [len(x) for x in tokenizer([format_input(r["claim"], r["known_article_evidence"]) for r in full_train])["input_ids"]]
    tok_out = [len(x) for x in tokenizer(text_target=[r["explanation"] for r in full_train])["input_ids"]]
    longest_in, longest_out = full_train[int(np.argmax(tok_in))], full_train[int(np.argmax(tok_out))]
    SMOKE = {"longest_input_claim_id": longest_in["claim_id"], "longest_input_tokens": int(max(tok_in)),
             "longest_target_claim_id": longest_out["claim_id"], "longest_target_tokens": int(max(tok_out))}
    for batch in BATCH_SETTINGS:
        try:
            set_seed(42)
            model = fresh_model().cuda()
            model.gradient_checkpointing_enable()
            collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True, label_pad_token_id=-100)
            n_sub = batch["per_device_train_batch_size"] * batch["gradient_accumulation_steps"]
            sub = [longest_in, longest_out] + [r for r in tr if r["claim_id"] not in (longest_in["claim_id"], longest_out["claim_id"])][: n_sub - 2]
            ds = E.Seq2SeqRows(sub, tokenizer)
            # (a) decoding check
            SMOKE["decoded_source"] = tokenizer.decode(ds[2]["input_ids"])
            SMOKE["decoded_target"] = tokenizer.decode(ds[2]["labels"], skip_special_tokens=True)
            SMOKE["original_target"] = sub[2]["explanation"]
            assert ds[2]["labels"][-1] == tokenizer.eos_token_id and SMOKE["decoded_target"].strip()
            assert ds[2]["input_ids"][-1] == tokenizer.eos_token_id
            # (b) target padding
            b = collator([ds[2], ds[3]])
            n_pad = int((b["labels"] == -100).sum())
            lens = [len(ds[2]["labels"]), len(ds[3]["labels"])]
            assert n_pad == abs(lens[0] - lens[1]), (n_pad, lens)
            assert set(b.keys()) >= {"input_ids", "attention_mask", "labels", "decoder_input_ids"}
            SMOKE["target_padding"] = {"label_lengths": lens, "padded_positions_minus100": n_pad}
            # (c) worst-case memory: the two longest examples in one micro-batch
            torch.cuda.reset_peak_memory_stats(); model.train()
            groups = [[ds[0], ds[1]]] if batch["per_device_train_batch_size"] == 2 else [[ds[0]], [ds[1]]]
            SMOKE["worst_case_batches"] = []
            for grp in groups:
                wb = {k: v.cuda() for k, v in collator(grp).items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
                    loss = model(**wb).loss
                loss.backward(); model.zero_grad(set_to_none=True)
                lval = loss.detach().item()
                assert math.isfinite(lval)
                SMOKE["worst_case_batches"].append({"shapes": {k: list(v.shape) for k, v in wb.items()}, "loss": lval})
                del wb, loss
            SMOKE["worst_case_peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
            # (d) one optimizer update through the trainer
            torch.cuda.reset_peak_memory_stats()
            # warmup_ratio=0 here only: with max_steps=1 a 5% warmup rounds to one step and the single update would use LR 0
            args = base_args(SMOKE_DIR, batch, max_steps=1, warmup_ratio=0.0, eval_strategy="no", save_strategy="no",
                             load_best_model_at_end=False, logging_steps=1)
            trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds, data_collator=collator,
                                     processing_class=tokenizer)
            p0 = model.lm_head.weight.detach().clone()
            out = trainer.train()
            SMOKE["one_update_train_loss"] = float(out.training_loss)
            SMOKE["parameters_changed"] = bool((model.lm_head.weight.detach() != p0).any())
            SMOKE["one_update_peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
            assert math.isfinite(SMOKE["one_update_train_loss"]), SMOKE
            assert SMOKE["parameters_changed"], SMOKE
            # (e) one generation
            model.config.use_cache = True
            g, _, capped, info = E.generate(model, tokenizer, [format_input(rows["validation"][0]["claim"],
                                            rows["validation"][0]["known_article_evidence"])], batch_size=1, desc="smoke")
            SMOKE["one_generation"] = {"claim_id": rows["validation"][0]["claim_id"], "text": g[0], "capped": capped[0],
                                       "seconds": info["seconds"]}
            SMOKE["batch_settings"] = batch; SMOKE["status"] = "passed"
            del trainer, model, collator, ds
            free_cuda()
            break
        except torch.OutOfMemoryError as exc:
            SMOKE.setdefault("oom_fallbacks", []).append({"batch": batch, "error": str(exc)[:300]})
            for n in ("trainer", "model", "wb", "loss"):
                globals().pop(n, None)
            gc.collect(); torch.cuda.empty_cache()
    assert SMOKE.get("status") == "passed", SMOKE
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    E.write_json(smoke_file, SMOKE)
    print(json.dumps(SMOKE, indent=1)[:3000])
BATCH = SMOKE["batch_settings"]
""")

md(r"""
## 4. Training

Full fine-tuning of all 248M parameters, starting from a fresh model: batch size 2 with 8 accumulation steps (16
examples per update), learning rate 5e-5 with 5% warmup and linear decay, BF16, and gradient checkpointing to save
memory. It runs for at most three epochs, checks validation loss after each one, stops early if the loss doesn't go
down, and keeps the checkpoint with the lowest loss. The epoch 1 checkpoint is kept as well.

*Train seconds* below is only the training steps of each epoch. Evaluation and saving are timed separately, and *wall
time* is the whole `trainer.train()` call.
""")

code(r"""
class EpochTimer(TrainerCallback):
    def __init__(self, path):
        self.path, self.rows, self.cur = path, [], {}
    def _now(self):
        torch.cuda.synchronize(); return time.perf_counter()
    def on_epoch_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats()
        self.cur = {"epoch_index": len(self.rows) + 1, "t_begin": self._now(), "step_begin": state.global_step}
    def on_epoch_end(self, args, state, control, **kw):
        self.cur["t_train_end"] = self._now(); self.cur["train_seconds"] = self.cur["t_train_end"] - self.cur["t_begin"]
        self.cur["step_end"] = state.global_step; self.cur["epoch"] = state.epoch
        self.cur["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    def on_evaluate(self, args, state, control, metrics=None, **kw):
        t = self._now(); self.cur["eval_seconds"] = t - self.cur.get("t_train_end", t); self.cur["t_eval_end"] = t
        self.cur["eval_loss"] = (metrics or {}).get("eval_loss")
    def on_save(self, args, state, control, **kw):
        t = self._now(); self.cur["save_seconds"] = t - self.cur.get("t_eval_end", t)
        self.cur["checkpoint"] = f"checkpoint-{state.global_step}"
        self.rows.append({k: v for k, v in self.cur.items() if not k.startswith("t_")})
        E.write_json(self.path, self.rows)

TRAIN_RECORD = OUT_DIR / "logs" / "training_record.json"
if (SELECTED_DIR / "config.json").exists() and TRAIN_RECORD.exists():
    TRAIN = json.loads(TRAIN_RECORD.read_text(encoding="utf-8"))
    print("training already complete; loaded record")
else:
    set_seed(42)
    model = fresh_model()
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_ds = E.Seq2SeqRows(rows["train"], tokenizer)
    val_ds = E.Seq2SeqRows(rows["validation"], tokenizer)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True, label_pad_token_id=-100)
    over = dict(num_train_epochs=2, logging_steps=1, save_only_model=True) if PIPELINE_TEST else {}
    args = base_args(RUN_DIR, BATCH, **over)
    timer = EpochTimer(OUT_DIR / "logs" / "epoch_timing.json")
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                             data_collator=collator, processing_class=tokenizer,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=1, early_stopping_threshold=0.0), timer])
    existing = sorted(RUN_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    resume = str(existing[-1]) if existing else None
    if resume:
        prev = OUT_DIR / "logs" / "epoch_timing.json"
        if prev.exists():
            timer.rows = json.loads(prev.read_text(encoding="utf-8"))
    print(f"params total={n_total:,} trainable={n_trainable:,} | batch={BATCH} bf16={BF16} | resume={resume}")
    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    st = trainer.state
    evals = [h for h in st.log_history if "eval_loss" in h]
    trains = [h for h in st.log_history if "loss" in h and "eval_loss" not in h]
    epoch_rows = []
    for i, ev in enumerate(evals, start=1):
        tl = [h["loss"] for h in trains if i - 1 < h["epoch"] <= i]
        t = next((r for r in timer.rows if r.get("step_end") == ev["step"]), {})
        epoch_rows.append({"epoch": i, "step": ev["step"], "checkpoint": f"checkpoint-{ev['step']}",
                           "eval_loss": ev["eval_loss"],
                           "mean_logged_train_loss_this_epoch": float(np.mean(tl)) if tl else None,
                           "train_seconds": t.get("train_seconds"), "eval_seconds": t.get("eval_seconds"),
                           "save_seconds": t.get("save_seconds"), "peak_mem_gib": t.get("peak_mem_gib")})
    best = st.best_model_checkpoint
    best_step = int(Path(best).name.split("-")[1])
    best_epoch = next(r["epoch"] for r in epoch_rows if r["step"] == best_step)
    trainer.model.config.use_cache = True
    trainer.save_model(str(SELECTED_DIR)); tokenizer.save_pretrained(str(SELECTED_DIR))
    TRAIN = {"model": E.MODEL_NAME, "revision": E.MODEL_REVISION, "tokenizer": type(tokenizer).__name__,
             "parameters_total": n_total, "parameters_trainable": n_trainable, "batch_settings": BATCH,
             "effective_batch": BATCH["per_device_train_batch_size"] * BATCH["gradient_accumulation_steps"],
             "bf16": BF16, "seeds": {"set_seed": 42, "seed": 42, "data_seed": 42},
             "training_args": {k: (str(v) if not isinstance(v, (int, float, bool, str, type(None), list, dict)) else v)
                               for k, v in args.to_dict().items()},
             "resumed_from": resume, "epochs_completed": len(evals), "global_steps": st.global_step,
             "max_epochs": args.num_train_epochs, "stopped_early": len(evals) < args.num_train_epochs,
             "epochs": epoch_rows, "best_checkpoint": best, "best_epoch": best_epoch,
             "best_eval_loss": st.best_metric, "epoch1_checkpoint": str(RUN_DIR / epoch_rows[0]["checkpoint"]),
             "train_runtime_reported": result.metrics.get("train_runtime"),
             "wall_seconds_trainer_train": wall,
             "wall_time_note": "wall time of trainer.train(): training + per-epoch evaluation + checkpoint saving + best-model reload",
             "log_history": st.log_history, "selected_model_dir": str(SELECTED_DIR),
             "split_manifest_sha256": SPLIT_MANIFEST_SHA256}
    E.write_json(TRAIN_RECORD, TRAIN)
    if IN_COLAB:
        shutil.copytree(SELECTED_DIR, PERSIST_MODEL_DIR, dirs_exist_ok=True)
    del trainer, model, train_ds, val_ds, collator
    free_cuda()
print(json.dumps({k: TRAIN[k] for k in ("parameters_total", "parameters_trainable", "batch_settings", "epochs_completed",
                                        "best_epoch", "best_eval_loss", "wall_seconds_trainer_train", "resumed_from")}, indent=1))
for r in TRAIN["epochs"]:
    print(r)
""")

code(r"""
import matplotlib.pyplot as plt
lh = TRAIN["log_history"]
tr_pts = [(h["epoch"], h["loss"]) for h in lh if "loss" in h and "eval_loss" not in h]
ev_pts = [(h["epoch"], h["eval_loss"]) for h in lh if "eval_loss" in h]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(*zip(*tr_pts), lw=1, alpha=.7, label="training loss (logged every 25 steps)")
ax.plot(*zip(*ev_pts), "o-", lw=2, label="validation loss (epoch end)")
ax.axvline(TRAIN["best_epoch"], ls="--", c="gray", lw=1); ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy")
ax.set_title(f"Flan-T5-base fine-tuning, selected epoch {TRAIN['best_epoch']}"); ax.legend()
fig.tight_layout(); fig.savefig(OUT_DIR / "results" / "loss_curve.png", dpi=150); plt.show()
""")

md(r"""
## 5. Generating explanations

The original Flan-T5 and my fine-tuned model each write an explanation for all 1,225 test claims, using the decoding
settings from the spec: beam search with 4 beams, no sampling, length penalty 1.0, and at most 960 new tokens. Both
models use identical settings, so any difference between them comes from the fine-tuning. Empty outputs and outputs
that hit the 960-token limit are counted, and so is the speed.

The second cell compares epoch 1 with the final epoch on validation. It's off by default (set
`UZAIR_VALIDATION_GEN=1` to run it). The runs on Ahnaf's evidence come later, in step 5c.
""")

code(r"""
# 4 prompts x 4 beams = 16 sequences: one output that runs to the 960-token cap holds back only its own small batch,
# and the KV cache at 960 tokens stays well inside an 8 GB GPU. Batching does not change the decoding settings.
GEN_BATCH = int(os.environ.get("UZAIR_GEN_BATCH", 4))
gen_kwargs = dict(E.GEN_KWARGS)
if PIPELINE_TEST:
    gen_kwargs["max_new_tokens"] = 64

def run_condition(name, split, model_dir, evidence_by_id=None, evidence_source="known_article", revision=None,
                  subset_ids=None, gen_override=None):
    path = OUT_DIR / "predictions" / f"{name}.raw.jsonl"
    info_path = OUT_DIR / "predictions" / f"{name}.generation.json"
    if path.exists() and info_path.exists():
        return E.read_jsonl(path), json.loads(info_path.read_text(encoding="utf-8"))
    rs = [r for r in rows[split] if (evidence_by_id is None or r["claim_id"] in evidence_by_id)
          and (subset_ids is None or r["claim_id"] in subset_ids)]
    ev = [(evidence_by_id[r["claim_id"]]["evidence"] if evidence_by_id else r["known_article_evidence"]) for r in rs]
    prompts = [format_input(r["claim"], e) for r, e in zip(rs, ev)]
    kw = {"revision": revision} if revision else {}
    gk = {**gen_kwargs, **(gen_override or {})}
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), **kw).cuda().eval()
    texts, ntok, capped, info = E.generate(model, tokenizer, prompts, batch_size=GEN_BATCH, gen_kwargs=gk, desc=name,
                                           log_path=OUT_DIR / "logs" / f"generation_{name}.log")
    del model
    free_cuda()
    info.update(condition=name, split=split, model=str(model_dir), revision=revision, evidence_source=evidence_source,
                gpu=ENV["gpu"], decoding_override=gen_override or {},
                eligible_n=len(subset_ids) if subset_ids is not None else len(rows[split]),
                subset="fixed random subset" if subset_ids is not None else None)
    out = []
    for r, e, t, n, c in zip(rs, ev, texts, ntok, capped):
        x = {"claim_id": r["claim_id"], "evidence_source": evidence_source, "generated_explanation": t,
             "reference": r["explanation"], "label": r["label"], "evidence": e, "generated_tokens": n, "length_capped": c}
        if evidence_by_id:
            x["article_id"] = evidence_by_id[r["claim_id"]].get("article_id")
            x["evidence_mode"] = evidence_by_id[r["claim_id"]].get("mode")
        out.append(x)
    E.write_jsonl(path, out); E.write_json(info_path, info)
    return out, info

def score_cached(name, preds, info):
    # Per-example BERTScore + ROUGE for one condition; cached on disk next to the predictions.
    path = OUT_DIR / "predictions" / f"{name}.jsonl"
    spath = OUT_DIR / "predictions" / f"{name}.scoring.json"
    if path.exists() and spath.exists():
        return E.read_jsonl(path), json.loads(spath.read_text(encoding="utf-8"))
    split = info["split"]
    ref_rows = {r["claim_id"]: r for r in rows[split]}
    per, micro, binfo = E.score_condition([ref_rows[p["claim_id"]] for p in preds],
                                          [p["generated_explanation"] for p in preds], device="cuda")
    scored = [{**p, **s} for p, s in zip(preds, per)]
    sinfo = {"bertscore": binfo, "rouge_micro_counts": micro, "split": split,
             "eligible_n": info.get("eligible_n", len(rows[split]))}
    E.write_jsonl(path, scored); E.write_json(spath, sinfo)
    return scored, sinfo

CONDITIONS = {}
CONDITIONS["test_pretrained_known"] = run_condition("test_pretrained_known", "test", E.MODEL_NAME, revision=E.MODEL_REVISION)
CONDITIONS["test_finetuned_known"] = run_condition("test_finetuned_known", "test", SELECTED_DIR)
for k, (_, info) in CONDITIONS.items():
    print(k, {x: info[x] for x in ("n", "seconds", "examples_per_second", "tokens_per_second", "blank_outputs",
                                   "length_capped_outputs", "generated_token_median", "generated_token_max", "batch_size")})
""")

code(r"""
# Epoch question: answered by validation loss per epoch (section 4). Optional descriptive check: validation
# generations from the epoch-1 checkpoint vs the selected checkpoint (2 x 972 beam-search generations; opt-in).
EPOCH1_DIR = Path(TRAIN["epoch1_checkpoint"])
RUN_VALIDATION_GEN = os.environ.get("UZAIR_VALIDATION_GEN", "1" if PIPELINE_TEST else "0") == "1"
if not RUN_VALIDATION_GEN:
    print("Optional validation BERTScore check for epoch 1 vs selected not run (set UZAIR_VALIDATION_GEN=1).")
elif TRAIN["best_epoch"] != 1:
    CONDITIONS["validation_epoch1_known"] = run_condition("validation_epoch1_known", "validation", EPOCH1_DIR)
    CONDITIONS["validation_selected_known"] = run_condition("validation_selected_known", "validation", SELECTED_DIR)
else:
    print("Epoch 1 is the selected checkpoint: one checkpoint is reported; no separate epoch comparison is generated.")

# Ahnaf's evidence files are run in step 5c, once the decoding setting has been chosen.
""")

md(r"""
## 5b. Fixing the repetition problem

With the spec settings, 345 of the fine-tuned model's 1,225 test outputs (28%) got stuck repeating a sentence until
they hit the 960-token limit. That pulls its BERTScore below the original model's, even though its ROUGE is higher.

To fix this without looking at the test set, I tried four decoding options on 300 randomly chosen validation claims
(`random.Random(42)`): no change, `no_repeat_ngram_size=3`, `no_repeat_ngram_size=4` and `repetition_penalty=1.2`.
Everything else stays the same. I decided in advance to keep whichever got the highest BERTScore F1, with fewer capped
outputs breaking a tie, and to apply nothing if "no change" won. The winner is then used for both models on the test
set, so the comparison stays fair. The results with the spec settings are still reported as they are.

Set `UZAIR_DECODING_FIX=0` to skip this part.
""")

code(r"""
import random
import pandas as pd
RUN_DECODING_FIX = os.environ.get("UZAIR_DECODING_FIX", "1") == "1"
FIX = {"status": "not run"}
if RUN_DECODING_FIX:
    val_ids = [r["claim_id"] for r in rows["validation"]]
    VALSUB = set(random.Random(42).sample(val_ids, min(300, len(val_ids))))
    CANDIDATES = {"baseline": {}, "nrng3": {"no_repeat_ngram_size": 3}, "nrng4": {"no_repeat_ngram_size": 4},
                  "reppen1p2": {"repetition_penalty": 1.2}}
    cand_rows = []
    for key, override in CANDIDATES.items():
        name = f"valsub_finetuned_{key}"
        preds, info = run_condition(name, "validation", SELECTED_DIR, subset_ids=VALSUB, gen_override=override)
        CONDITIONS[name] = (preds, info)
        scored, _ = score_cached(name, preds, info)
        cand_rows.append({"candidate": key, "override": override, "n": len(scored),
                          **{f"{m}_{p}": float(np.mean([s[f"{m}_{p}"] for s in scored]))
                             for m in E.METRICS for p in ("precision", "recall", "f1")},
                          "length_capped": info["length_capped_outputs"], "blank": info["blank_outputs"],
                          "median_tokens": info["generated_token_median"], "seconds": info["seconds"]})
    CAND = pd.DataFrame(cand_rows)
    best = sorted(cand_rows, key=lambda r: (-r["bertscore_f1"], r["length_capped"]))[0]
    FIX = {"status": "selected", "rule": "max validation-subset mean BERTScore F1; ties -> fewer length-capped",
           "validation_subset_n": len(VALSUB), "validation_subset_ids": sorted(VALSUB),
           "selected": best["candidate"], "selected_override": best["override"], "candidates": cand_rows}
    E.write_json(OUT_DIR / "results" / "decoding_fix_selection.json", FIX)
    print(CAND[["candidate", "n", "bertscore_precision", "bertscore_recall", "bertscore_f1", "rougeL_f1",
                "length_capped", "median_tokens", "seconds"]].to_string(index=False))
    print("selected:", best["candidate"], best["override"])
    if best["candidate"] == "baseline":
        FIX["status"] = "baseline selected: no decoding fix applied to test"
        E.write_json(OUT_DIR / "results" / "decoding_fix_selection.json", FIX)
    else:
        CONDITIONS["test_pretrained_known_fix"] = run_condition("test_pretrained_known_fix", "test", E.MODEL_NAME,
                                                                revision=E.MODEL_REVISION, gen_override=best["override"])
        CONDITIONS["test_finetuned_known_fix"] = run_condition("test_finetuned_known_fix", "test", SELECTED_DIR,
                                                               gen_override=best["override"])
        for k in ("test_pretrained_known_fix", "test_finetuned_known_fix"):
            info = CONDITIONS[k][1]
            print(k, {x: info[x] for x in ("n", "seconds", "length_capped_outputs", "generated_token_median", "gen_kwargs")})
""")

md(r"""
## 5c. Ahnaf's evidence

Ahnaf's retriever gives two files with three sentences per test claim:

- `ahnaf_retrieved_test.jsonl`: sentences from the article his retriever picked. This is the full system.
- `ahnaf_gold_article_test.jsonl`: his sentences from the correct article. Comparing the two shows how much the wrong
  article picks cost.

Both go through my fine-tuned model unchanged, with the decoding setting chosen in 5b. Only the evidence differs from
my own known-article run, so the scores can be compared claim by claim. The original Flan-T5 also runs on both
files with the same settings, which gives a fair baseline for the full system. Set `UZAIR_UPSTREAM_SPEC=1` to also run them
with the spec decoding, which takes about two hours per file because of the repetition loops.
""")

code(r"""
UPSTREAM_FILES = {"retrieved": RETRIEVED_PATH, "gold_article": GOLD_ARTICLE_PATH}
UPSTREAM_OVERRIDE = FIX.get("selected_override") if FIX.get("status") == "selected" else {}
RUN_UPSTREAM_SPEC = os.environ.get("UZAIR_UPSTREAM_SPEC", "0") == "1"
tid = {r["claim_id"]: r for r in rows["test"]}
RETRIEVAL, UPSTREAM_EVIDENCE = {}, {}
for tag, path in UPSTREAM_FILES.items():
    if not path.exists():
        RETRIEVAL[tag] = {"status": "pending", "expected_path": str(path)}
        continue
    ev_by_id, cov = E.load_retrieved_evidence(path, rows["test"])
    UPSTREAM_EVIDENCE[tag] = ev_by_id
    settings = ([("_fix", UPSTREAM_OVERRIDE)] if UPSTREAM_OVERRIDE else []) + \
               ([("", {})] if RUN_UPSTREAM_SPEC or not UPSTREAM_OVERRIDE else [])
    runs = {}
    for suffix, override in settings:
        name = f"test_finetuned_{tag}{suffix}"
        CONDITIONS[name] = run_condition(name, "test", SELECTED_DIR, evidence_by_id=ev_by_id,
                                         evidence_source=f"ahnaf_{tag}", gen_override=override or None)
        runs[name] = override
    for suffix, override in settings:    # original Flan-T5 on the same evidence: the end-to-end baseline
        name = f"test_pretrained_{tag}{suffix}"
        CONDITIONS[name] = run_condition(name, "test", E.MODEL_NAME, revision=E.MODEL_REVISION, evidence_by_id=ev_by_id,
                                         evidence_source=f"ahnaf_{tag}", gen_override=override or None)
        runs[name] = override
    first = CONDITIONS[next(iter(runs))][0]
    over = E.prompt_length_report([{**tid[x["claim_id"]], "known_article_evidence": x["evidence"]} for x in first], tokenizer)
    RETRIEVAL[tag] = {"status": "run", "path": str(path), "conditions": runs, "inputs_over_512": over["inputs_over_512"],
                      **{k: v for k, v in cov.items() if k != "path"}}
    info = CONDITIONS[next(iter(runs))][1]
    print(tag, {x: info[x] for x in ("n", "seconds", "length_capped_outputs", "blank_outputs", "generated_token_median")})
if len(UPSTREAM_EVIDENCE) == 2:
    r, g = UPSTREAM_EVIDENCE["retrieved"], UPSTREAM_EVIDENCE["gold_article"]
    shared = [c for c in r if c in g]
    RETRIEVAL["retrieved_article_matches_gold"] = {"claims": len(shared),
                                                   "same_article": sum(r[c]["article_id"] == g[c]["article_id"] for c in shared)}
E.write_json(OUT_DIR / "results" / "retrieval_condition_status.json", RETRIEVAL)
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "missing_ids"} if isinstance(v, dict) else v)
                  for k, v in RETRIEVAL.items()}, indent=1))
""")

md(r"""
## 6. Scores

BERTScore F1 is the main metric (bert-score 0.3.13, roberta-large, layer 17, no IDF weighting, no baseline
rescaling). Texts longer than its 512-token limit get clipped by the scorer, and the notebook counts how many. ROUGE-1,
ROUGE-2 and ROUGE-L (with stemming) are reported too. Every metric has precision, recall and F1.

Scores are averaged over claims, split by label, averaged across the four labels, and for ROUGE also pooled over the
whole test set. An empty output counts as zero rather than being dropped.
""")

code(r"""
import pandas as pd
SCORED, TABLES, BS_INFO = {}, [], {}
eligible = {"test": len(rows["test"]), "validation": len(rows["validation"])}
for name, (preds, info) in CONDITIONS.items():
    scored, sinfo = score_cached(name, preds, info)
    SCORED[name] = scored; BS_INFO[name] = sinfo
    TABLES += E.aggregate_table(name, scored, sinfo["rouge_micro_counts"],
                                info.get("eligible_n", eligible[sinfo["split"]]))
AGG = pd.DataFrame(TABLES)
AGG.to_csv(OUT_DIR / "results" / "aggregate_scores.csv", index=False)
E.write_json(OUT_DIR / "results" / "aggregate_scores.json", TABLES)
E.write_json(OUT_DIR / "results" / "scorer_settings.json", {k: v["bertscore"] for k, v in BS_INFO.items()})
for k, v in BS_INFO.items():
    b = v["bertscore"]
    print(f"{k}: bertscore hash={b['hash']} refs>cap={b['references_over_capacity']} preds>cap={b['predictions_over_capacity']} blank={b['blank_predictions_scored_zero']}")
main = AGG[AGG.aggregation.str.startswith("macro_over")].pivot_table(index="condition", columns="metric", values=["precision", "recall", "f1"])
pd.set_option("display.precision", 4); pd.set_option("display.width", 200)
main
""")

code(r"""
by_label = AGG[AGG.aggregation.isin(["by_gold_label", "macro_across_gold_labels", "corpus_micro"])]
by_label[["condition", "metric", "aggregation", "gold_label", "n", "precision", "recall", "f1"]]
""")

code(r"""
# Paired changes on the same IDs, with 95% bootstrap CIs from resampling article groups (2,000 draws).
def article_groups(split):
    return {r["claim_id"]: norm_key(r["main_text"]) for r in rows[split]}
PAIRS = [("finetuning_effect", "test_pretrained_known", "test_finetuned_known", "test")]
if "validation_epoch1_known" in SCORED:
    PAIRS.append(("epoch1_vs_selected_validation", "validation_epoch1_known", "validation_selected_known", "validation"))
for suffix in ("_fix", ""):    # Ahnaf's evidence against my known-article evidence, same model and decoding
    for tag in ("retrieved", "gold_article"):
        if f"test_finetuned_{tag}{suffix}" in SCORED and f"test_finetuned_known{suffix}" in SCORED:
            PAIRS.append((f"{tag}_vs_known_evidence{suffix}", f"test_finetuned_known{suffix}",
                          f"test_finetuned_{tag}{suffix}", "test"))
        if f"test_pretrained_{tag}{suffix}" in SCORED and f"test_finetuned_{tag}{suffix}" in SCORED:
            PAIRS.append((f"finetuning_effect_{tag}{suffix}", f"test_pretrained_{tag}{suffix}",
                          f"test_finetuned_{tag}{suffix}", "test"))
        if f"test_pretrained_{tag}{suffix}" in SCORED and f"test_pretrained_known{suffix}" in SCORED:
            PAIRS.append((f"pretrained_{tag}_vs_known_evidence{suffix}", f"test_pretrained_known{suffix}",
                          f"test_pretrained_{tag}{suffix}", "test"))
    if f"test_finetuned_retrieved{suffix}" in SCORED and f"test_finetuned_gold_article{suffix}" in SCORED:
        PAIRS.append((f"retrieved_vs_gold_article{suffix}", f"test_finetuned_gold_article{suffix}",
                      f"test_finetuned_retrieved{suffix}", "test"))
for key in ("nrng3", "nrng4", "reppen1p2"):
    if f"valsub_finetuned_{key}" in SCORED:
        PAIRS.append((f"valsub_{key}_vs_baseline", "valsub_finetuned_baseline", f"valsub_finetuned_{key}", "validation"))
if "test_finetuned_known_fix" in SCORED:
    PAIRS.append(("finetuning_effect_with_fix", "test_pretrained_known_fix", "test_finetuned_known_fix", "test"))
    PAIRS.append(("decoding_fix_effect_finetuned", "test_finetuned_known", "test_finetuned_known_fix", "test"))
    PAIRS.append(("decoding_fix_effect_pretrained", "test_pretrained_known", "test_pretrained_known_fix", "test"))
PAIRED = []
for label, a, b, split in PAIRS:
    for r in E.paired_comparison(SCORED[a], SCORED[b], article_groups(split)):
        PAIRED.append({"comparison": label, "a": a, "b": b, **r})
PAIRED_DF = pd.DataFrame(PAIRED)
PAIRED_DF.to_csv(OUT_DIR / "results" / "paired_comparisons.csv", index=False)
PAIRED_DF[PAIRED_DF.part == "f1"][["comparison", "metric", "n_pairs", "mean_a", "mean_b", "mean_change_b_minus_a",
                                    "ci95_low", "ci95_high", "share_improved"]]
""")

code(r"""
# How much do the retriever's wrong picks cost? Split the test claims by whether it found the correct article and
# compare the retrieved run with the gold-article run on each part.
ARTICLE_SPLIT = None
sfx = next((s for s in ("_fix", "") if f"test_finetuned_retrieved{s}" in SCORED and f"test_finetuned_gold_article{s}" in SCORED), None)
if sfx is not None:
    ret = {p["claim_id"]: p for p in SCORED[f"test_finetuned_retrieved{sfx}"]}
    gold = {p["claim_id"]: p for p in SCORED[f"test_finetuned_gold_article{sfx}"]}
    known = {p["claim_id"]: p for p in SCORED[f"test_finetuned_known{sfx}"]}
    split_rows = []
    for part, ids in (("correct article", [c for c in ret if ret[c]["article_id"] == gold[c]["article_id"]]),
                      ("wrong article", [c for c in ret if ret[c]["article_id"] != gold[c]["article_id"]]),
                      ("all", list(ret))):
        row = {"retriever_result": part, "claims": len(ids)}
        for m in E.METRICS:
            for name, src in (("retrieved", ret), ("gold_article", gold), ("known_article", known)):
                row[f"{m}_f1_{name}"] = float(np.mean([src[c][f"{m}_f1"] for c in ids])) if ids else None
        split_rows.append(row)
    ARTICLE_SPLIT = pd.DataFrame(split_rows)
    ARTICLE_SPLIT.to_csv(OUT_DIR / "results" / "retrieval_correct_vs_wrong_article.csv", index=False)
    show = ["retriever_result", "claims"] + [f"{m}_f1_{n}" for m in ("bertscore", "rougeL")
                                             for n in ("retrieved", "gold_article", "known_article")]
    print(ARTICLE_SPLIT[show].to_string(index=False))
else:
    print("Ahnaf's evidence files not supplied yet; nothing to split.")
""")

code(r"""
# Copying / evidence-support diagnostics and the verbatim-reference subset.
DIAG = {}
test_by_id = {r["claim_id"]: r for r in rows["test"]}
verbatim = {cid for cid, r in test_by_id.items() if norm_key(r["explanation"]) in norm_key(r["main_text"])}
for name, sc in SCORED.items():
    if not name.startswith("test_"):
        continue
    cr = [E.ngram_copy_rate(p["generated_explanation"], [e["text"] for e in p["evidence"]]) for p in sc]
    ins = [p for p in sc if p["claim_id"] in verbatim]; outs = [p for p in sc if p["claim_id"] not in verbatim]
    DIAG[name] = {"mean_4gram_copy_rate_from_evidence": float(np.mean(cr)),
                  "share_outputs_mostly_copied(>=0.8)": float(np.mean(np.array(cr) >= 0.8)),
                  "verbatim_reference_subset_n": len(ins),
                  "bertscore_f1_verbatim_subset": float(np.mean([p["bertscore_f1"] for p in ins])) if ins else None,
                  "bertscore_f1_other": float(np.mean([p["bertscore_f1"] for p in outs])) if outs else None,
                  "rougeL_f1_verbatim_subset": float(np.mean([p["rougeL_f1"] for p in ins])) if ins else None,
                  "rougeL_f1_other": float(np.mean([p["rougeL_f1"] for p in outs])) if outs else None,
                  "blank": int(sum(1 for p in sc if not p["generated_explanation"])),
                  "length_capped": int(sum(1 for p in sc if p["length_capped"])),
                  "median_generated_tokens": float(np.median([p["generated_tokens"] for p in sc]))}
E.write_json(OUT_DIR / "results" / "copy_and_support_diagnostics.json", DIAG)
pd.DataFrame(DIAG).T
""")

code(r"""
# Headline chart: mean per-claim F1 by condition and metric (test, known-article evidence).
sub = AGG[(AGG.aggregation.str.startswith("macro_over")) & AGG.condition.str.startswith("test_")]
pv = sub.pivot(index="metric", columns="condition", values="f1").loc[list(E.METRICS)]
ax = pv.plot.bar(figsize=(7, 4), rot=0)
ax.set_ylabel("mean per-claim F1"); ax.set_title("Generated vs journalist explanations (test, n=%d)" % eligible["test"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "results" / "f1_by_condition.png", dpi=150); plt.show()
""")

md(r"""
## 7. Looking at examples

Scores don't say whether an explanation is actually correct, so here are three test claims side by side: the best, a
middle one and the worst by BERTScore. Claims whose reference is copied word for word from the article are left out.
Each one shows the claim, the evidence, the journalist's explanation and what each model wrote. The support check
lists words and numbers in the output that aren't in the evidence, which makes made-up details easy to spot.
""")

code(r"""
ft = SCORED["test_finetuned_known"]; base = {p["claim_id"]: p for p in SCORED["test_pretrained_known"]}
nonverb = [p for p in ft if p["claim_id"] not in verbatim and p["generated_explanation"]]
success = max(nonverb, key=lambda p: p["bertscore_f1"])
failure = min(nonverb, key=lambda p: p["bertscore_f1"])
median_case = sorted(nonverb, key=lambda p: p["bertscore_f1"])[len(nonverb) // 2]
REVIEW = []
for tag, p in (("success", success), ("typical (median)", median_case), ("failure", failure)):
    r = test_by_id[p["claim_id"]]
    ev = [e["text"] for e in p["evidence"]]
    item = {"case": tag, "claim_id": p["claim_id"], "label": p["label"], "claim": r["claim"], "evidence": ev,
            "reference": p["reference"], "finetuned_prediction": p["generated_explanation"],
            "pretrained_prediction": base[p["claim_id"]]["generated_explanation"],
            "scores_finetuned": {m: round(p[f"{m}_f1"], 4) for m in E.METRICS},
            "scores_pretrained": {m: round(base[p["claim_id"]][f"{m}_f1"], 4) for m in E.METRICS},
            "copy_rate_4gram": E.ngram_copy_rate(p["generated_explanation"], ev),
            "support": E.support_report(p["generated_explanation"], ev)}
    if "test_finetuned_known_fix" in SCORED:
        fx = {q["claim_id"]: q for q in SCORED["test_finetuned_known_fix"]}[p["claim_id"]]
        item["finetuned_fix_prediction"] = fx["generated_explanation"]
        item["scores_finetuned_fix"] = {m: round(fx[f"{m}_f1"], 4) for m in E.METRICS}
        item["support_fix"] = E.support_report(fx["generated_explanation"], ev)
    REVIEW.append(item)
    print("=" * 110, f"\n{tag.upper()}  claim_id={item['claim_id']}  label={item['label']}  F1={item['scores_finetuned']}")
    print("CLAIM:", item["claim"]); print("EVIDENCE:")
    for i, t in enumerate(ev, 1):
        print(f"  {i}. {t}")
    print("REFERENCE:", item["reference"][:1200]); print("FINE-TUNED:", item["finetuned_prediction"])
    print("PRETRAINED:", item["pretrained_prediction"])
    if "finetuned_fix_prediction" in item:
        print("FINE-TUNED + FIX:", item["finetuned_fix_prediction"], "| F1:", item["scores_finetuned_fix"])
    for s in item["support"]:
        print(f"  support: share_terms_in_evidence={s['share_terms_in_evidence']}, unsupported terms={s['terms_not_in_evidence'][:12]}, "
              f"numbers not in evidence={s['numbers_not_in_evidence']}")
E.write_json(OUT_DIR / "results" / "qualitative_review.json", REVIEW)
""")

md(r"""
## 8. Using the model

`generate_explanation(claim_id, claim, evidence)` loads the fine-tuned model and writes an explanation for one claim,
using the same prompt and decoding as above. It returns the ID, the text and where the evidence came from. It never
sees the reference or the label. With no evidence it returns an empty explanation and `status="missing_evidence"`
instead of guessing. Pass `gen_kwargs=E.FIXED_GEN_KWARGS` to use the repetition fix.
""")

code(r"""
ex = rows["test"][1]
print(json.dumps(E.generate_explanation(ex["claim_id"], ex["claim"], ex["known_article_evidence"],
                                        model_dir=SELECTED_DIR, evidence_source="known_article"), indent=1, ensure_ascii=False))
print(json.dumps(E.generate_explanation("no-evidence-demo", ex["claim"], [], model_dir=SELECTED_DIR), indent=1))
E._DEFAULT_GENERATOR = None; gc.collect(); torch.cuda.empty_cache()
""")

md(r"""
## 9. Run record

Saves `run_metadata.json` with library versions, data hashes, training details and decoding settings, so the run can
be checked or repeated later.
""")

code(r"""
gen_info = {k: v[1] for k, v in CONDITIONS.items()}
RUN = {"title": "Explainable Fact-Checking of Public Health Claims: explanation generator (Uzair Dastagir Mohammed)",
       "pipeline_test": PIPELINE_TEST, "environment": ENV, "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
       "source_archive_sha256": AUDIT["source_archive"]["sha256"], "data_counts": AUDIT["counts"],
       "exclusions": AUDIT["exclusions"]["by_reason"], "token_coverage": TOKEN_REPORT, "smoke_check": SMOKE,
       "training": {k: v for k, v in TRAIN.items() if k != "log_history"}, "generation": gen_info,
       "decoding": E.GEN_KWARGS if not PIPELINE_TEST else gen_kwargs, "scoring": {k: v["bertscore"] for k, v in BS_INFO.items()},
       "retrieved_condition": {k: v for k, v in RETRIEVAL.items() if k != "missing_ids"},
       "decoding_fix": {k: v for k, v in FIX.items() if k != "validation_subset_ids"},
       "outputs": sorted(str(p.relative_to(OUT_DIR)) for p in OUT_DIR.rglob("*") if p.is_file())}
E.write_json(OUT_DIR / "run_metadata.json", RUN)
print(json.dumps({k: RUN[k] for k in ("split_manifest_sha256", "exclusions", "outputs")}, indent=1))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "A100"}
_root = Path(__file__).resolve().parents[1]
# In the team repo this file sits in generation/tools/ and the notebook goes in generation/.
out = (_root if _root.name == "generation" else _root / "notebooks") / "uzair_flant5_explanations.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
nbf.validate(nb)
print("wrote", out, len(cells), "cells")
