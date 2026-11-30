"""Training, generation, scoring and inference helpers for the Flan-T5 explanation generator.

Imported by ``notebooks/uzair_flant5_explanations.ipynb``. Heavy libraries (torch, transformers,
bert_score) are imported lazily inside the functions that need them.
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

import numpy as np

from pubhealth_common import format_input, norm_key, select_evidence, split_sentences, terms

MODEL_NAME = "google/flan-t5-base"
MODEL_REVISION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
MAX_INPUT_TOKENS = 512
MAX_TARGET_TOKENS = 960
LABELS = ("true", "false", "mixture", "unproven")
GEN_KWARGS = dict(do_sample=False, num_beams=4, length_penalty=1.0, max_new_tokens=960)
# Spec decoding plus the anti-repetition setting chosen on validation data (see RUN_REPORT.md).
FIXED_GEN_KWARGS = {**GEN_KWARGS, "no_repeat_ngram_size": 3}
BERTSCORE_KWARGS = dict(model_type="roberta-large", num_layers=17, idf=False,
                        rescale_with_baseline=False, use_fast_tokenizer=True, return_hash=True)
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")
METRICS = ("bertscore", *ROUGE_TYPES)


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------
class Seq2SeqRows:
    """Minimal map-style dataset holding only the model fields (input_ids, attention_mask, labels)."""

    def __init__(self, rows, tokenizer, evidence_key="known_article_evidence"):
        self.meta = [{"claim_id": r["claim_id"], "label": r["label"]} for r in rows]
        sources = [format_input(r["claim"], r[evidence_key]) for r in rows]
        enc = tokenizer(sources, max_length=MAX_INPUT_TOKENS, truncation=True)
        tgt = tokenizer(text_target=[r["explanation"] for r in rows], max_length=MAX_TARGET_TOKENS,
                        truncation=True)
        self.items = [{"input_ids": i, "attention_mask": a, "labels": l}
                      for i, a, l in zip(enc["input_ids"], enc["attention_mask"], tgt["input_ids"])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def prompt_length_report(rows, tokenizer, evidence_key="known_article_evidence") -> dict:
    """Token counts (with special tokens) before truncation; logs prompts over the 512 cap."""
    src = [len(x) for x in tokenizer([format_input(r["claim"], r[evidence_key]) for r in rows])["input_ids"]]
    tgt = [len(x) for x in tokenizer(text_target=[r["explanation"] for r in rows])["input_ids"]]
    def st(a):
        a = np.asarray(a)
        return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99)), "max": int(a.max())}
    return {"n": len(rows), "input": st(src), "target": st(tgt),
            "inputs_over_512": int(sum(x > MAX_INPUT_TOKENS for x in src)),
            "targets_over_960": int(sum(x > MAX_TARGET_TOKENS for x in tgt)),
            "ids_inputs_over_512": [r["claim_id"] for r, x in zip(rows, src) if x > MAX_INPUT_TOKENS]}


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def generate(model, tokenizer, prompts, batch_size=4, gen_kwargs=None, desc="generate", log_path=None):
    """Deterministic beam search; batches sorted by prompt length. Returns (texts, info).

    Progress lines are printed and, if ``log_path`` is given, appended to that file (visible while a
    headless notebook run is still executing).
    """
    import torch
    gen_kwargs = dict(GEN_KWARGS if gen_kwargs is None else gen_kwargs)
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    lengths = [len(x) for x in tokenizer(prompts, max_length=MAX_INPUT_TOKENS, truncation=True)["input_ids"]]
    order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
    texts, n_tokens, capped = [None] * len(prompts), [0] * len(prompts), [False] * len(prompts)
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    oom_splits = 0

    def run_batch(idx):
        nonlocal oom_splits
        try:
            enc = tokenizer([prompts[i] for i in idx], max_length=MAX_INPUT_TOKENS, truncation=True,
                            padding=True, return_tensors="pt").to(device)
            out = model.generate(**enc, **gen_kwargs).tolist()
        except torch.OutOfMemoryError:
            if len(idx) == 1:
                raise
            oom_splits += 1
            torch.cuda.empty_cache()
            half = len(idx) // 2
            run_batch(idx[:half])
            run_batch(idx[half:])
            return
        for i, seq in zip(idx, out):
            body = seq[1:]                                  # drop decoder start token
            has_eos = eos in body
            body = body[:body.index(eos)] if has_eos else [t for t in body if t != pad]
            n_tokens[i] = len(body) + (1 if has_eos else 0)
            capped[i] = not has_eos
            texts[i] = tokenizer.decode(body, skip_special_tokens=True).strip()

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize()
    with torch.inference_mode():
        for b in range(0, len(order), batch_size):
            run_batch(order[b:b + batch_size])
            done = min(b + batch_size, len(order))
            if (b // batch_size) % 10 == 0 or done == len(order):
                msg = (f"[{desc}] {done}/{len(order)}  {time.perf_counter() - t0:.0f}s  "
                       f"capped_so_far={sum(capped)} oom_splits={oom_splits}")
                print(msg, flush=True)
                if log_path:
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(msg + "\n")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    info = {"n": len(prompts), "seconds": elapsed, "examples_per_second": len(prompts) / elapsed if elapsed else None,
            "generated_tokens_total": int(sum(n_tokens)),
            "tokens_per_second": sum(n_tokens) / elapsed if elapsed else None,
            "batch_size": batch_size, "oom_batch_splits": oom_splits, "gen_kwargs": gen_kwargs,
            "blank_outputs": int(sum(1 for t in texts if not t)),
            "length_capped_outputs": int(sum(capped)),
            "generated_token_median": float(np.median(n_tokens)) if n_tokens else None,
            "generated_token_max": int(max(n_tokens)) if n_tokens else None}
    return texts, n_tokens, capped, info


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
def _installed_version(dist):
    try:
        import importlib.metadata as ilm
        return ilm.version(dist)
    except Exception:
        return None


def bertscore_per_claim(preds, refs, device=None, batch_size=32):
    """Per-claim BERTScore P/R/F (blank predictions get zeros) plus hash and truncation counts."""
    import bert_score
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERTSCORE_KWARGS["model_type"], use_fast=True)
    cap = tok.model_max_length
    ref_len = [len(x) for x in tok(refs, add_special_tokens=True)["input_ids"]]
    pred_len = [len(x) for x in tok(preds, add_special_tokens=True)["input_ids"]]
    keep = [i for i, p in enumerate(preds) if p.strip()]
    P = np.zeros(len(preds)); R = np.zeros(len(preds)); F = np.zeros(len(preds))
    scorer_hash = None
    if keep:
        (p, r, f), scorer_hash = bert_score.score([preds[i] for i in keep], [refs[i] for i in keep],
                                                  device=device, batch_size=batch_size, **BERTSCORE_KWARGS)
        P[keep], R[keep], F[keep] = p.numpy(), r.numpy(), f.numpy()
    info = {"hash": scorer_hash, "settings": {**BERTSCORE_KWARGS, "batch_size": batch_size},
            "bert_score_module_version": bert_score.__version__,
            "bert_score_installed_version": _installed_version("bert-score"), "token_capacity": cap,
            "references_over_capacity": int(sum(x > cap for x in ref_len)),
            "predictions_over_capacity": int(sum(x > cap for x in pred_len)),
            "blank_predictions_scored_zero": len(preds) - len(keep)}
    return P, R, F, info


def _rouge_tokenizer():
    from rouge_score import tokenizers
    return tokenizers.DefaultTokenizer(use_stemmer=True)


def _ngrams(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_per_claim(preds, refs):
    """Per-claim ROUGE P/R/F (rouge_score, stemmer) and pooled micro counts (M, G, R)."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    tk = _rouge_tokenizer()
    per = {m: {"precision": [], "recall": [], "f1": []} for m in ROUGE_TYPES}
    micro = {m: {"M": 0, "G": 0, "R": 0} for m in ROUGE_TYPES}
    for pred, ref in zip(preds, refs):
        s = scorer.score(ref, pred)                     # score(target, prediction)
        for m in ROUGE_TYPES:
            per[m]["precision"].append(s[m].precision)
            per[m]["recall"].append(s[m].recall)
            per[m]["f1"].append(s[m].fmeasure)
        pt, rt = tk.tokenize(pred), tk.tokenize(ref)
        for n, m in ((1, "rouge1"), (2, "rouge2")):
            pg, rg = _ngrams(pt, n), _ngrams(rt, n)
            micro[m]["M"] += sum((pg & rg).values())
            micro[m]["G"] += sum(pg.values())
            micro[m]["R"] += sum(rg.values())
        micro["rougeL"]["M"] += _lcs_len(rt, pt)
        micro["rougeL"]["G"] += len(pt)
        micro["rougeL"]["R"] += len(rt)
    per = {m: {k: np.asarray(v) for k, v in d.items()} for m, d in per.items()}
    return per, micro


def micro_prf(M, G, R):
    return (M / G if G else 0.0, M / R if R else 0.0, 2 * M / (G + R) if (G + R) else 0.0)


def score_condition(rows, preds, device=None):
    """Attach per-example P/R/F for all four metrics. Returns (scored_rows, micro, bertscore_info)."""
    refs = [r["explanation"] for r in rows]
    P, R, F, binfo = bertscore_per_claim(preds, refs, device=device)
    rouge, micro = rouge_per_claim(preds, refs)
    scored = []
    for i, r in enumerate(rows):
        out = {"bertscore_precision": float(P[i]), "bertscore_recall": float(R[i]), "bertscore_f1": float(F[i])}
        for m in ROUGE_TYPES:
            out[f"{m}_precision"] = float(rouge[m]["precision"][i])
            out[f"{m}_recall"] = float(rouge[m]["recall"][i])
            out[f"{m}_f1"] = float(rouge[m]["f1"][i])
        scored.append(out)
    return scored, micro, binfo


def aggregate_table(condition, pred_rows, micro, eligible_n):
    """Rows: macro over claims (= support-weighted), by gold label, macro across labels, ROUGE micro."""
    table = []
    n = len(pred_rows)
    cov = n / eligible_n if eligible_n else None
    by_label = {l: [r for r in pred_rows if r["label"] == l] for l in LABELS}
    for m in METRICS:
        def mean(rows, part):
            return float(np.mean([r[f"{m}_{part}"] for r in rows])) if rows else float("nan")
        base = {"condition": condition, "metric": m, "evaluated_n": n, "coverage": cov}
        table.append({**base, "aggregation": "macro_over_claims (= support_weighted_over_labels)",
                      "gold_label": "all", "n": n,
                      "precision": mean(pred_rows, "precision"), "recall": mean(pred_rows, "recall"),
                      "f1": mean(pred_rows, "f1")})
        sub = {}
        for l, rows in by_label.items():
            sub[l] = rows
            table.append({**base, "aggregation": "by_gold_label", "gold_label": l, "n": len(rows),
                          "precision": mean(rows, "precision"), "recall": mean(rows, "recall"),
                          "f1": mean(rows, "f1")})
        if all(sub[l] for l in LABELS):
            table.append({**base, "aggregation": "macro_across_gold_labels", "gold_label": "all", "n": n,
                          **{p: float(np.mean([mean(sub[l], p) for l in LABELS]))
                             for p in ("precision", "recall", "f1")}})
        else:
            table.append({**base, "aggregation": "macro_across_gold_labels", "gold_label": "all", "n": n,
                          "precision": None, "recall": None, "f1": None,
                          "note": "unavailable: a gold-label group is missing"})
        if m in ROUGE_TYPES:
            p, r, f = micro_prf(**micro[m])
            table.append({**base, "aggregation": "corpus_micro", "gold_label": "all", "n": n,
                          "precision": p, "recall": r, "f1": f, **{f"micro_{k}": v for k, v in micro[m].items()}})
    return table


def paired_comparison(rows_a, rows_b, groups, n_boot=2000, seed=42):
    """Paired change B - A on shared IDs for each metric/part, with article-group bootstrap 95% CI."""
    a = {r["claim_id"]: r for r in rows_a}
    b = {r["claim_id"]: r for r in rows_b}
    ids = [i for i in a if i in b]
    g_index = {}
    gid = np.array([g_index.setdefault(groups.get(i, i), len(g_index)) for i in ids])
    rng = np.random.default_rng(seed)
    n_groups = len(g_index)
    samples = rng.integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.bincount(gid, minlength=n_groups).astype(float)
    out = []
    for m in METRICS:
        for part in ("precision", "recall", "f1"):
            k = f"{m}_{part}"
            d = np.array([b[i][k] - a[i][k] for i in ids])
            sums = np.bincount(gid, weights=d, minlength=n_groups)
            boot = sums[samples].sum(1) / counts[samples].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.append({"metric": m, "part": part, "n_pairs": len(ids), "n_article_groups": n_groups,
                        "mean_a": float(np.mean([a[i][k] for i in ids])),
                        "mean_b": float(np.mean([b[i][k] for i in ids])),
                        "mean_change_b_minus_a": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
                        "share_improved": float(np.mean(d > 0)), "share_worse": float(np.mean(d < 0))})
    return out


# --------------------------------------------------------------------------------------
# Qualitative diagnostics
# --------------------------------------------------------------------------------------
def support_report(prediction, evidence_texts, reference=None):
    """Per generated sentence: content terms and numbers absent from the supplied evidence."""
    ev_terms = set().union(*(terms(t) for t in evidence_texts)) if evidence_texts else set()
    ev_text = " ".join(evidence_texts).casefold()
    rows = []
    for s in split_sentences(prediction):
        st = terms(s)
        unsupported = sorted(st - ev_terms)
        nums = [t for t in st if any(c.isdigit() for c in t)]
        rows.append({"sentence": s, "content_terms": len(st),
                     "share_terms_in_evidence": (1 - len(unsupported) / len(st)) if st else None,
                     "terms_not_in_evidence": unsupported,
                     "numbers_not_in_evidence": [n for n in nums if n not in ev_text],
                     "copied_from_evidence": norm_key(s) in norm_key(" ".join(evidence_texts))})
    return rows


def ngram_copy_rate(prediction, evidence_texts, n=4):
    """Share of the prediction's word n-grams that occur in the supplied evidence."""
    tk = _rouge_tokenizer()
    p = _ngrams(tk.tokenize(prediction), n)
    e = _ngrams(tk.tokenize(" ".join(evidence_texts)), n)
    total = sum(p.values())
    return (sum((p & e).values()) / total) if total else 0.0


# --------------------------------------------------------------------------------------
# Retrieved evidence (Ahnaf's hand-off)
# --------------------------------------------------------------------------------------
def load_retrieved_evidence(path, rows, k=3):
    """Join upstream retrieval output by claim_id.

    Accepted JSONL fields per line: ``claim_id``, ``article_id`` (optional) and either
    ``article_text`` (selected article -> same sentence selector; article source is the only change)
    or ``sentences`` (ranked final sentences, strings or {text,...}; passed through -> end-to-end).
    Returns (evidence_by_id, coverage_report).
    """
    by_id = {r["claim_id"]: r for r in rows}
    up = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            up[str(x["claim_id"])] = x
    evidence, modes = {}, collections.Counter()
    for cid, x in up.items():
        if cid not in by_id:
            continue
        if x.get("article_text"):
            ev = select_evidence(by_id[cid]["claim"], x["article_text"], k)
            mode = "selected_article+same_selector"
        else:
            sents = x.get("sentences") or []
            sents = [s["text"] if isinstance(s, dict) else str(s) for s in sents][:k]
            ev = [{"rank": i, "sentence_index": None, "text": t} for i, t in enumerate(sents, 1)]
            mode = "pipeline_final_sentences"
        modes[mode] += 1
        evidence[cid] = {"article_id": x.get("article_id"), "evidence": ev, "mode": mode}
    missing = [cid for cid in by_id if cid not in evidence or not evidence[cid]["evidence"]]
    report = {"path": str(path), "upstream_rows": len(up), "eligible": len(rows),
              "covered": len(rows) - len(missing), "coverage": (len(rows) - len(missing)) / len(rows),
              "missing_ids": missing, "modes": dict(modes)}
    return evidence, report


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
class ExplanationGenerator:
    """Loads the saved tokenizer + checkpoint and generates one explanation with the frozen prompt."""

    def __init__(self, model_dir, device=None, gen_kwargs=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.model_dir = str(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir).to(self.device).eval()
        self.model.config.use_cache = True
        self.gen_kwargs = dict(GEN_KWARGS if gen_kwargs is None else gen_kwargs)

    def __call__(self, claim_id, claim, evidence, evidence_source="supplied"):
        ev = list(evidence or [])
        if ev and not isinstance(ev[0], dict):
            ev = [{"rank": i, "sentence_index": None, "text": str(t)} for i, t in enumerate(ev, 1)]
        ev = [e for e in sorted(ev, key=lambda e: e.get("rank", 0)) if str(e.get("text", "")).strip()][:3]
        provenance = {"evidence_source": evidence_source,
                      "sentences": [{k: e.get(k) for k in ("rank", "sentence_index", "text")} for e in ev]}
        if not ev:
            return {"claim_id": claim_id, "status": "missing_evidence", "generated_explanation": "",
                    "evidence_provenance": provenance}
        texts, _, capped, _ = generate(self.model, self.tokenizer, [format_input(claim, ev)],
                                       batch_size=1, gen_kwargs=self.gen_kwargs, desc="infer")
        return {"claim_id": claim_id, "status": "ok", "generated_explanation": texts[0],
                "length_capped": capped[0], "evidence_provenance": provenance,
                "model_dir": self.model_dir}


_DEFAULT_GENERATOR: ExplanationGenerator | None = None


def generate_explanation(claim_id, claim, evidence, model_dir=None, evidence_source="supplied", gen_kwargs=None):
    """Module-level convenience wrapper around a cached ExplanationGenerator.

    ``gen_kwargs`` defaults to the spec decoding (GEN_KWARGS); pass FIXED_GEN_KWARGS for the
    validation-selected anti-repetition setting.
    """
    global _DEFAULT_GENERATOR
    gk = dict(GEN_KWARGS if gen_kwargs is None else gen_kwargs)
    if (_DEFAULT_GENERATOR is None or (model_dir and str(model_dir) != _DEFAULT_GENERATOR.model_dir)
            or _DEFAULT_GENERATOR.gen_kwargs != gk):
        if model_dir is None and _DEFAULT_GENERATOR is None:
            raise ValueError("model_dir is required on first call")
        _DEFAULT_GENERATOR = ExplanationGenerator(model_dir or _DEFAULT_GENERATOR.model_dir, gen_kwargs=gk)
    return _DEFAULT_GENERATOR(claim_id, claim, evidence, evidence_source)
