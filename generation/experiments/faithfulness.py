"""Faithfulness check: is each generated sentence supported by the evidence the model was given?

An NLI (natural language inference) model reads a premise and a hypothesis and says whether the premise entails the
hypothesis, contradicts it, or neither. Here the premise is the three evidence sentences and the hypothesis is one
generated sentence. Per explanation this gives:

    support       mean entailment probability over its sentences
    supported     every sentence entailed (p_entail > 0.5)
    contradicted  at least one sentence contradicted (p_contradict > 0.5)

BERTScore and ROUGE compare with the journalist's wording; this checks the evidence instead, so it can catch an
explanation that sounds right but states something the evidence doesn't say. The journalists' own explanations are
scored the same way as a reference point (they often use facts from the full article, not just three sentences).

    python experiments/faithfulness.py            # all test prediction files in outputs/predictions
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import explain_lib as E  # noqa: E402
from pubhealth_common import norm_key, split_sentences  # noqa: E402

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
TEAM_REPO = ROOT.name == "generation"          # code in generation/ of the team repo
PROJECT = ROOT.parent if TEAM_REPO else ROOT
MAIN_OUT = PROJECT / "outputs" / "generation" if TEAM_REPO else PROJECT / "outputs"
PRED = MAIN_OUT / "predictions"
EXP_OUT = PROJECT / "outputs" / "generation" / "experiments" if TEAM_REPO else PROJECT / "outputs" / "experiments"
OUT = EXP_OUT / "faithfulness"
CONDITIONS = ["test_pretrained_known", "test_finetuned_known", "test_pretrained_known_fix", "test_finetuned_known_fix",
              "test_pretrained_gold_article_fix", "test_finetuned_gold_article_fix",
              "test_pretrained_retrieved_fix", "test_finetuned_retrieved_fix"]


class NLI:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).cuda().eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = labels["entailment"], labels["contradiction"]

    def __call__(self, pairs, batch=32):
        probs = []
        with self.torch.inference_mode():
            for i in range(0, len(pairs), batch):
                prem, hyp = zip(*pairs[i:i + batch])
                enc = self.tok(list(prem), list(hyp), truncation="longest_first", max_length=512, padding=True,
                               return_tensors="pt").to("cuda")
                probs.append(self.model(**enc).logits.float().softmax(-1).cpu().numpy())
        p = np.concatenate(probs) if probs else np.zeros((0, 3))
        return p[:, self.i_ent], p[:, self.i_con]


def score(nli, items):
    """items: list of (claim_id, label, evidence_text, generated_text). Returns per-claim rows."""
    pairs, owner = [], []
    for k, (_, _, ev, text) in enumerate(items):
        sents = split_sentences(text)[:12] or [text or "."]   # looping outputs: the first 12 sentences are enough
        for s in sents:
            pairs.append((ev, s))
            owner.append(k)
    ent, con = nli(pairs)
    owner = np.array(owner)
    rows = []
    for k, (cid, label, _, text) in enumerate(items):
        e, c = ent[owner == k], con[owner == k]
        rows.append({"claim_id": cid, "label": label, "n_sentences": int(len(e)), "support": float(e.mean()),
                     "supported": bool((e > 0.5).all()), "contradicted": bool((c > 0.5).any()),
                     "min_entail": float(e.min()), "max_contradict": float(c.max())})
    return rows


def summarize(name, rows):
    s = {"condition": name, "n": len(rows)}
    s["support"] = 100 * np.mean([r["support"] for r in rows])
    s["fully_supported_pct"] = 100 * np.mean([r["supported"] for r in rows])
    s["contradicted_pct"] = 100 * np.mean([r["contradicted"] for r in rows])
    for lab in E.LABELS:
        sub = [r for r in rows if r["label"] == lab]
        s[f"support_{lab}"] = 100 * np.mean([r["support"] for r in sub])
        s[f"contradicted_pct_{lab}"] = 100 * np.mean([r["contradicted"] for r in sub])
    return s


def paired(a_rows, b_rows, groups, key, n_boot=2000, seed=42):
    a = {r["claim_id"]: float(r[key]) for r in a_rows}
    b = {r["claim_id"]: float(r[key]) for r in b_rows}
    ids = sorted(set(a) & set(b))
    gmap = {}
    gid = np.array([gmap.setdefault(groups[i], len(gmap)) for i in ids])
    d = np.array([b[i] - a[i] for i in ids])
    sums, cnt = np.bincount(gid, d, len(gmap)), np.bincount(gid, minlength=len(gmap)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(gmap), (n_boot, len(gmap)))
    boot = sums[draws].sum(1) / cnt[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = {r["claim_id"]: r for r in E.read_jsonl(PROJECT / "data" / "prepared" / "test.jsonl")}
    groups = {cid: norm_key(r["main_text"]) for cid, r in test.items()}
    nli = NLI()
    per, summ = {}, []
    jobs = {"journalist_reference": [(cid, r["label"], " ".join(e["text"] for e in r["known_article_evidence"]),
                                      r["explanation"]) for cid, r in test.items()]}
    for c in CONDITIONS:
        preds = E.read_jsonl(PRED / f"{c}.jsonl")
        jobs[c] = [(p["claim_id"], p["label"], " ".join(e["text"] for e in p["evidence"]), p["generated_explanation"])
                   for p in preds]
    # Extra test runs from the experiments (other seeds, learning rates, prompts). They all used the claim's own
    # known-article evidence, which comes from test.jsonl.
    exp_pred = EXP_OUT / "predictions"
    for p in sorted(exp_pred.glob("test_*.jsonl")):
        jobs[p.stem] = [(x["claim_id"], x["label"],
                         " ".join(e["text"] for e in test[x["claim_id"]]["known_article_evidence"]),
                         x["generated_explanation"]) for x in E.read_jsonl(p)]
    for name, items in jobs.items():
        path = OUT / f"{name}.jsonl"
        if path.exists():
            per[name] = E.read_jsonl(path)
        else:
            per[name] = score(nli, items)
            E.write_jsonl(path, per[name])
        summ.append(summarize(name, per[name]))
        s = summ[-1]
        print(f"{name:34s} support {s['support']:.1f}  fully supported {s['fully_supported_pct']:.1f}%  "
              f"contradicted {s['contradicted_pct']:.1f}%")
    with open(OUT / "faithfulness_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    comps = [("test_pretrained_known_fix", "test_finetuned_known_fix"),
             ("test_pretrained_retrieved_fix", "test_finetuned_retrieved_fix"),
             ("test_finetuned_gold_article_fix", "test_finetuned_retrieved_fix"),
             ("test_finetuned_known", "test_finetuned_known_fix")]
    out = []
    for a, b in comps:
        for key in ("support", "contradicted"):
            m, lo, hi = paired(per[a], per[b], groups, key)
            out.append({"a": a, "b": b, "metric": key, "change_b_minus_a": m, "ci95_low": lo, "ci95_high": hi})
            print(f"{b} - {a}: {key} {m:+.2f} ({lo:+.2f}, {hi:+.2f})")
    with open(OUT / "faithfulness_paired.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    E.write_json(OUT / "settings.json", {"nli_model": NLI_MODEL, "premise": "the 3 evidence sentences the model was given",
                                         "hypothesis": "each generated sentence (first 12 at most)",
                                         "supported": "every sentence p_entail > 0.5",
                                         "contradicted": "any sentence p_contradict > 0.5"})


if __name__ == "__main__":
    main()
