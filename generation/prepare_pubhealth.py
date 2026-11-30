#!/usr/bin/env python
"""Prepare PUBHEALTH for Uzair's Flan-T5 explanation generator.

Reads the three TSV members of the original PUBHEALTH.zip (the archive is never modified),
recovers logical records, cleans and validates them, removes duplicates and holdout overlap,
freezes train / validation / test partitions and writes:

    data/prepared/train.jsonl          cleaned training rows   (source: train.tsv)
    data/prepared/validation.jsonl     ~10% grouped, stratified hold-out of train.tsv
    data/prepared/test.jsonl           cleaned dev.tsv (the project test set)
    data/prepared/split_manifest.jsonl disposition of every active TSV record
    data/prepared/excluded_rows.jsonl  exclusion ledger
    data/prepared/data_audit.json      counts, reasons, hashes, tokenizer statistics, checks

Usage:
    python prepare_pubhealth.py --zip data/raw/PUBHEALTH.zip --out-dir data/prepared
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import platform
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from pubhealth_common import (
    SELECTOR_DESCRIPTION,
    clean_text,
    format_input,
    norm_key,
    select_evidence,
    terms,
)

MEMBERS = {"train": "PUBHEALTH/train.tsv", "dev": "PUBHEALTH/dev.tsv", "archive_test": "PUBHEALTH/test.tsv"}
COLUMNS = ["claim_id", "claim", "date_published", "explanation", "fact_checkers",
           "main_text", "sources", "label", "subjects"]
LABELS = ("true", "false", "mixture", "unproven")
REVIEWED_MISMATCH_ID = "11514"
MODEL_NAME = "google/flan-t5-base"
MODEL_REVISION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
MAX_INPUT_TOKENS = 512
MAX_TARGET_TOKENS = 960
SEED = 42

ANCHOR_RE = {"active": re.compile(r"^(\d+)\t"), "archive_test": re.compile(r"^(\d+)\t(\d+)\t")}


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
def _unquote(field: str) -> str:
    if len(field) >= 2 and field[0] == '"' and field[-1] == '"':
        return field[1:-1].replace('""', '"')
    return field


def parse_member(raw: bytes, member: str, kind: str) -> tuple[list[dict], dict]:
    """Split a TSV member into anchor-delimited blocks and parse each block.

    kind: "active" (train/dev, 9 columns) or "archive_test" (leading export index, 10 cols).
    Returns (blocks, stats). Line numbers are 1-based physical lines; line 1 is the header.
    """
    text = raw.decode("utf-8-sig")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in lines]
    header = lines[0].split("\t")
    expected_header = COLUMNS if kind == "active" else [""] + COLUMNS
    ncols = len(expected_header)
    id_col = 0 if kind == "active" else 1
    anchor_re = ANCHOR_RE[kind]

    blocks, orphan_lines, cur = [], [], None
    for lineno, line in enumerate(lines[1:], start=2):
        m = anchor_re.match(line)
        if m:
            cur = {"source_file": member, "line_start": lineno, "line_end": lineno,
                   "anchor_id": m.group(id_col + 1), "lines": [line]}
            blocks.append(cur)
        elif cur is None:
            orphan_lines.append(lineno)
        else:
            cur["lines"].append(line)
            cur["line_end"] = lineno

    method_counts = collections.Counter()
    for b in blocks:
        body = "\n".join(b.pop("lines")).rstrip("\n")
        b["parse_method"], b["fields"], b["error"] = None, None, None
        # 1) strict quoted TSV
        try:
            rows = [r for r in csv.reader(io.StringIO(body), delimiter="\t", quotechar='"',
                                          doublequote=True, strict=True) if r]
            if len(rows) != 1:
                raise ValueError(f"{len(rows)} rows in block")
            row = rows[0]
            if len(row) != ncols:
                raise ValueError(f"{len(row)} columns, expected {ncols}")
            if row[id_col].strip() != b["anchor_id"]:
                raise ValueError(f"claim_id {row[id_col]!r} != anchor {b['anchor_id']!r}")
            if kind == "archive_test" and not row[0].strip().isdigit():
                raise ValueError("non-numeric export index")
            b["parse_method"], b["fields"] = "strict_quoted_tsv", row
        except (csv.Error, ValueError) as exc:
            strict_error = f"{type(exc).__name__}: {exc}"
            # 2) literal tab split, accepted only if column count, anchor ID and label agree
            parts = body.split("\t")
            label_ok = len(parts) == ncols and clean_text(_unquote(parts[-2])).lower() in LABELS
            if len(parts) == ncols and parts[id_col].strip() == b["anchor_id"] and label_ok:
                b["parse_method"], b["fields"] = "literal_tab_split", [_unquote(p) for p in parts]
            else:
                b["error"] = (f"strict parse failed ({strict_error}); literal split gave "
                              f"{len(parts)} columns, label_ok={label_ok}")
        method_counts[b["parse_method"] or "unresolved"] += 1
        if b["fields"] is not None and kind == "archive_test":
            b["fields"] = b["fields"][1:]          # drop the export index
    stats = {
        "member": member,
        "header_ok": header == expected_header,
        "physical_data_lines": len(lines) - 1,
        "nonblank_data_lines": sum(1 for ln in lines[1:] if ln.strip()),
        "record_starts": len(blocks),
        "orphan_lines_before_first_anchor": orphan_lines,
        "parse_methods": dict(method_counts),
    }
    return blocks, stats


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def connect_by_keys(records: list[dict], key_fns) -> list[int]:
    """Component id (index of the earliest member) for records sharing any key."""
    uf, first_seen = UnionFind(len(records)), {}
    for i, r in enumerate(records):
        for name, fn in key_fns:
            k = fn(r)
            if not k:
                continue
            if (name, k) in first_seen:
                uf.union(first_seen[(name, k)], i)
            else:
                first_seen[(name, k)] = i
    return [uf.find(i) for i in range(len(records))]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def substantive(text: str, min_alpha_words: int = 1) -> bool:
    return sum(1 for w in text.split() if re.search(r"[^\W\d_]", w)) >= min_alpha_words


RATING_RE = re.compile(
    r"\bwe rate (?:this|the|that|it)?\s*(?:claim|statement|story|item|rumor)?\s*(?:as\s+)?"
    r"(pants on fire|mostly false|mostly true|half[- ]true|false|true|mixture|unproven)\b",
    re.I)
RATING_TO_LABEL = {"pants on fire": "false", "mostly false": "false", "false": "false",
                   "mostly true": "true", "true": "true", "half true": "mixture",
                   "half-true": "mixture", "mixture": "mixture", "unproven": "unproven"}


def review_flag(rec: dict) -> str | None:
    """Heuristic flag for human review: explicit rating phrase disagrees with the label."""
    m = RATING_RE.search(rec["explanation"])
    if not m:
        return None
    implied = RATING_TO_LABEL[m.group(1).lower().replace("half-true", "half true")]
    if implied != rec["label"]:
        return (f"explanation says 'we rate ... {m.group(1)}' (implies {implied}) "
                f"but archive label is {rec['label']}")
    return None


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=True)
        return (lambda texts: [len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]],
                f"transformers.AutoTokenizer(use_fast=True) {MODEL_NAME}@{MODEL_REVISION}")
    except ImportError:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        return (lambda texts: [len(e.ids) for e in tok.encode_batch(texts)],
                f"tokenizers.Tokenizer (tokenizer.json, with </s>) {MODEL_NAME}@{MODEL_REVISION}")


def length_stats(values: list[int]) -> dict:
    a = np.asarray(values)
    return {"n": int(a.size), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": int(a.max()), "mean": float(a.mean())}


# --------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------
def build(zip_path: Path, out_dir: Path, team_manifest: Path | None, tokenizer_stats: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_bytes = zip_path.read_bytes()
    audit: dict = {
        "source_archive": {"path": str(zip_path), "sha256": sha256_bytes(zip_bytes), "members": {}},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "policy": {
            "cleaning": "html.unescape; strip tags; control chars -> space; drop zero-width; "
                        "Unicode NFC; collapse whitespace; strip",
            "comparison_key": "NFKC; curly->straight quotes; casefold; collapse whitespace",
            "labels": list(LABELS),
            "substantive": "claim, main_text and explanation must each contain >=1 word with a letter",
            "within_split_duplicates": "connect records sharing norm claim_id or norm claim; keep "
                                       "earliest if fully equivalent (claim, main_text, explanation, "
                                       "label); quarantine whole group on any conflict",
            "holdout_isolation": "drop train candidates sharing norm claim_id, claim, main_text or "
                                 "explanation with the cleaned dev.tsv holdout",
            "partition": "train rows grouped by shared norm main_text or explanation; first fold of "
                         "StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) -> validation",
            "evidence_selector": SELECTOR_DESCRIPTION,
        },
    }
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = zf.namelist()
    parsed = {}
    for split, member in MEMBERS.items():
        if member not in names:
            raise SystemExit(f"missing archive member {member}; found {names}")
        raw = zf.read(member)
        kind = "active" if split in ("train", "dev") else "archive_test"
        blocks, stats = parse_member(raw, member, kind)
        stats["sha256"] = sha256_bytes(raw)
        audit["source_archive"]["members"][member] = stats
        parsed[split] = blocks

    excluded: list[dict] = []
    manifest: list[dict] = []

    def exclude(rec: dict, reason: str, details=None):
        rec["disposition"], rec["reason"] = "excluded", reason
        excluded.append({"claim_id": rec["claim_id"], "source_file": rec["source_file"],
                         "line_start": rec["line_start"], "line_end": rec["line_end"],
                         "reason": reason, "details": details})

    # ---- 1-2: parse, clean, validate -------------------------------------------------
    active: dict[str, list[dict]] = {}
    review_items = []
    for split in ("train", "dev"):
        recs = []
        for b in parsed[split]:
            rec = {"claim_id": b["anchor_id"], "source_file": b["source_file"],
                   "line_start": b["line_start"], "line_end": b["line_end"],
                   "parse_method": b["parse_method"], "source_split": split,
                   "disposition": None, "reason": None}
            manifest.append(rec)
            if b["fields"] is None:
                exclude(rec, "unresolved_tsv_record", b["error"])
                continue
            f = dict(zip(COLUMNS, b["fields"]))
            rec.update(claim_id=f["claim_id"].strip(), claim=clean_text(f["claim"]),
                       main_text=clean_text(f["main_text"]), explanation=clean_text(f["explanation"]),
                       label=f["label"].strip().lower())
            if rec["label"] not in LABELS:
                exclude(rec, "invalid_label", {"label": f["label"]})
                continue
            missing = [k for k in ("claim", "main_text", "explanation") if not substantive(rec[k])]
            if missing:
                exclude(rec, "missing_substantive_field", {"fields": missing})
                continue
            flag = review_flag(rec)
            if flag:
                review_items.append({"claim_id": rec["claim_id"], "source_split": split,
                                     "source_file": rec["source_file"],
                                     "line_start": rec["line_start"], "reason": flag})
            recs.append(rec)
        active[split] = recs

    # reviewed claim/article mismatch in dev
    mismatch_check = {"claim_id": REVIEWED_MISMATCH_ID, "found": False, "verified": False}
    for rec in active["dev"]:
        if rec["claim_id"] == REVIEWED_MISMATCH_ID:
            claim_l, art_l, exp_l = (rec[k].casefold() for k in ("claim", "main_text", "explanation"))
            shared = sorted(terms(rec["claim"]) & terms(rec["main_text"]))
            mismatch_check.update(
                found=True,
                claim=rec["claim"],
                article_start=rec["main_text"][:300],
                explanation_start=rec["explanation"][:300],
                claim_mentions_merck=("merck" in claim_l),
                claim_mentions_painkiller=any(w in claim_l for w in ("painkiller", "pain killer", "vioxx", "pain")),
                article_mentions_merck=("merck" in art_l),
                article_mentions_climate=("climate" in art_l),
                explanation_mentions_climate=("climate" in exp_l),
                claim_article_shared_terms=shared)
            mismatch_check["verified"] = bool(
                mismatch_check["claim_mentions_merck"] and not mismatch_check["article_mentions_merck"]
                and mismatch_check["article_mentions_climate"] and mismatch_check["explanation_mentions_climate"])
    audit["reviewed_mismatch"] = mismatch_check
    if mismatch_check["verified"]:
        kept_dev = []
        for r in active["dev"]:
            if r["claim_id"] == REVIEWED_MISMATCH_ID:
                exclude(r, "reviewed_claim_article_mismatch", {
                    "note": "claim about Merck painkiller; article and explanation discuss climate investment",
                    "claim_article_shared_terms": mismatch_check["claim_article_shared_terms"]})
            else:
                kept_dev.append(r)
        active["dev"] = kept_dev

    # ---- 3: within-split duplicate groups ----------------------------------------------
    dup_summary = {}
    for split in ("train", "dev"):
        recs = active[split]
        comp = connect_by_keys(recs, [("id", lambda r: norm_key(r["claim_id"])),
                                      ("claim", lambda r: norm_key(r["claim"]))])
        groups = collections.defaultdict(list)
        for i, c in enumerate(comp):
            groups[c].append(i)
        keep, n_equiv_dropped, n_conflict_groups, n_conflict_rows = [], 0, 0, 0
        for c, idxs in sorted(groups.items()):
            if len(idxs) == 1:
                keep.append(idxs[0])
                continue
            members = [recs[i] for i in idxs]
            conflicts = [k for k in ("claim", "main_text", "explanation", "label")
                         if len({norm_key(m[k]) for m in members}) > 1]
            ids = [m["claim_id"] for m in members]
            if conflicts:
                n_conflict_groups += 1
                n_conflict_rows += len(idxs)
                for m in members:
                    exclude(m, "duplicate_group_conflict", {"group_claim_ids": ids, "conflicting_fields": conflicts})
            else:
                keep.append(idxs[0])
                for m in members[1:]:
                    n_equiv_dropped += 1
                    exclude(m, "duplicate_equivalent_later_copy", {"kept_claim_id": members[0]["claim_id"],
                                                                    "group_claim_ids": ids})
        active[split] = [recs[i] for i in sorted(keep)]
        dup_summary[split] = {"groups_with_multiple_records": sum(1 for g in groups.values() if len(g) > 1),
                              "equivalent_copies_dropped": n_equiv_dropped,
                              "conflict_groups": n_conflict_groups, "conflict_rows_quarantined": n_conflict_rows}
    audit["duplicates"] = dup_summary

    # ---- 3b: train vs holdout isolation ------------------------------------------------
    holdout = active["dev"]
    fields4 = ("claim_id", "claim", "main_text", "explanation")
    holdout_keys = {f: {norm_key(r[f]) for r in holdout} for f in fields4}
    kept_train, overlap_field_counts = [], collections.Counter()
    for r in active["train"]:
        matched = [f for f in fields4 if norm_key(r[f]) in holdout_keys[f]]
        if matched:
            overlap_field_counts.update(matched)
            exclude(r, "holdout_overlap", {"matched_fields": matched})
        else:
            kept_train.append(r)
    audit["holdout_overlap"] = {"rows_removed": len(active["train"]) - len(kept_train),
                                "matched_field_counts": dict(overlap_field_counts)}

    # ---- 4: freeze partitions ----------------------------------------------------------
    comp = connect_by_keys(kept_train, [("article", lambda r: norm_key(r["main_text"])),
                                        ("explanation", lambda r: norm_key(r["explanation"]))])
    labels = np.array([r["label"] for r in kept_train])
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    _, val_idx = next(sgkf.split(np.zeros(len(kept_train)), labels, groups=np.array(comp)))
    val_set = set(int(i) for i in val_idx)
    for i, r in enumerate(kept_train):
        r["partition_group"] = int(comp[i])
    partitions = {
        "train": [r for i, r in enumerate(kept_train) if i not in val_set],
        "validation": [r for i, r in enumerate(kept_train) if i in val_set],
        "test": holdout,
    }
    audit["partition"] = {"train_groups": len(set(comp)),
                          "multi_record_groups": sum(1 for v in collections.Counter(comp).values() if v > 1)}

    if team_manifest is not None:
        team = {}
        for line in team_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                team[str(row["claim_id"])] = row.get("split") or row.get("disposition")   # team repo uses "disposition"
        # Source order, so the row order (and a retrain) doesn't depend on the scikit-learn version.
        pool = kept_train + holdout
        partitions = {s: [r for r in pool if team.get(r["claim_id"]) == s] for s in ("train", "validation", "test")}
        for r in pool:
            if r["claim_id"] not in team:
                exclude(r, "absent_from_team_manifest")
        audit["team_manifest"] = {"path": str(team_manifest), "sha256": sha256_file(team_manifest),
                                  "ids_in_manifest": len(team),
                                  "ids_not_in_prepared_data": sorted(set(team) - {r["claim_id"] for r in pool})}

    for split, recs in partitions.items():
        for r in recs:
            r["disposition"] = split

    # ---- evidence ---------------------------------------------------------------------
    for recs in partitions.values():
        for r in recs:
            r["known_article_evidence"] = select_evidence(r["claim"], r["main_text"])

    # ---- 5: write artifacts -----------------------------------------------------------
    out_fields = ("claim_id", "claim", "main_text", "explanation", "label", "known_article_evidence")
    out_files = {}
    for split, recs in partitions.items():
        p = out_dir / f"{split}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as fh:
            for r in recs:
                fh.write(json.dumps({k: r[k] for k in out_fields}, ensure_ascii=False) + "\n")
        out_files[split] = p

    man_path = out_dir / "split_manifest.jsonl"
    with man_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in manifest:
            fh.write(json.dumps({
                "claim_id": r["claim_id"], "source_split": r["source_split"], "source_file": r["source_file"],
                "line_start": r["line_start"], "line_end": r["line_end"], "parse_method": r["parse_method"],
                "label": r.get("label"), "disposition": r["disposition"], "reason": r["reason"],
                "partition_group": r.get("partition_group"),
            }, ensure_ascii=False) + "\n")
    exc_path = out_dir / "excluded_rows.jsonl"
    with exc_path.open("w", encoding="utf-8", newline="\n") as fh:
        for e in excluded:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ---- checks -----------------------------------------------------------------------
    checks: dict = {}
    all_rows = [r for recs in partitions.values() for r in recs]
    checks["every_active_record_has_disposition"] = all(r["disposition"] for r in manifest)
    checks["required_fields_present_and_nonempty"] = all(
        all(r.get(k) not in (None, "") for k in out_fields[:5]) and isinstance(r["known_article_evidence"], list)
        for r in all_rows)
    checks["labels_valid"] = all(r["label"] in LABELS for r in all_rows)
    checks["claim_ids_unique"] = len({r["claim_id"] for r in all_rows}) == len(all_rows)
    checks["evidence_well_formed"] = all(
        1 <= len(r["known_article_evidence"]) <= 3
        and [e["rank"] for e in r["known_article_evidence"]] == list(range(1, len(r["known_article_evidence"]) + 1))
        for r in all_rows)
    pairwise = {}
    names3 = list(partitions)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = names3[i], names3[j]
            pairwise[f"{a}|{b}"] = {
                f: len({norm_key(r[f]) for r in partitions[a]} & {norm_key(r[f]) for r in partitions[b]})
                for f in fields4}
    checks["pairwise_exact_normalized_overlap"] = pairwise
    checks["zero_pairwise_overlap"] = all(v == 0 for d in pairwise.values() for v in d.values())
    within = {s: {f: len(recs) - len({norm_key(r[f]) for r in recs}) for f in ("claim_id", "claim")}
              for s, recs in partitions.items()}
    checks["within_split_duplicate_ids_or_claims"] = within
    checks["records_without_evidence"] = sum(1 for r in all_rows if not r["known_article_evidence"])
    audit["checks"] = checks

    # ---- counts, reasons, hashes ------------------------------------------------------
    audit["counts"] = {
        s: {"rows": len(recs), **{l: sum(1 for r in recs if r["label"] == l) for l in LABELS}}
        for s, recs in partitions.items()}
    audit["counts"]["total"] = {k: sum(audit["counts"][s][k] for s in partitions) for k in ["rows", *LABELS]}
    audit["exclusions"] = {
        "total": len(excluded),
        "by_reason": dict(collections.Counter(e["reason"] for e in excluded)),
        "by_reason_and_source": dict(collections.Counter(f"{e['source_file']}:{e['reason']}" for e in excluded)),
    }
    audit["review_flags_for_human_review"] = review_items
    audit["evidence_stats"] = {
        s: dict(collections.Counter(len(r["known_article_evidence"]) for r in recs)) for s, recs in partitions.items()}
    audit["reference_verbatim_in_article"] = {
        s: sum(1 for r in recs if norm_key(r["explanation"]) in norm_key(r["main_text"]))
        for s, recs in partitions.items()}

    # archive test is reserved: counted only, never written as an evaluation split
    at_blocks = parsed["archive_test"]
    at_labels = collections.Counter(clean_text(b["fields"][7]).lower() for b in at_blocks if b["fields"])
    audit["archive_test_reserved"] = {
        "note": "archive test.tsv parsed for integrity only; reserved outside project evaluation",
        "record_starts": len(at_blocks), "parsed": sum(1 for b in at_blocks if b["fields"]),
        "unresolved": [{"claim_id": b["anchor_id"], "line_start": b["line_start"], "line_end": b["line_end"]}
                       for b in at_blocks if not b["fields"]],
        "label_counts": dict(at_labels)}

    if tokenizer_stats:
        count_fn, tok_desc = load_tokenizer()
        tstats = {"tokenizer": tok_desc, "counts_include_special_tokens": True,
                  "max_input_tokens": MAX_INPUT_TOKENS, "max_target_tokens": MAX_TARGET_TOKENS}
        for s, recs in partitions.items():
            inp = count_fn([format_input(r["claim"], r["known_article_evidence"]) for r in recs])
            tgt = count_fn([r["explanation"] for r in recs])
            tstats[s] = {"formatted_input": length_stats(inp), "gold_explanation": length_stats(tgt),
                         "inputs_over_512": int(sum(x > MAX_INPUT_TOKENS for x in inp)),
                         "targets_over_960": int(sum(x > MAX_TARGET_TOKENS for x in tgt))}
        audit["tokenizer_stats"] = tstats

    audit["output_sha256"] = {p.name: sha256_file(p) for p in [*out_files.values(), man_path, exc_path]}
    audit["split_manifest_sha256"] = audit["output_sha256"]["split_manifest.jsonl"]
    audit["limitations"] = [
        "Only exact normalised overlap is removed; near-duplicate wording across splits is not audited.",
        "Archive labels are kept as the source labels; subject-matter label correctness is not verified "
        "(heuristic rating-phrase disagreements are listed for human review only).",
        "Evidence is selected from each claim's own known article (generator input preparation, not retrieval).",
    ]
    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=here / "data/raw/PUBHEALTH.zip")
    ap.add_argument("--out-dir", type=Path, default=here / "data/prepared")
    ap.add_argument("--team-manifest", type=Path, default=None,
                    help="optional frozen team manifest JSONL with {claim_id, split}")
    ap.add_argument("--no-tokenizer-stats", action="store_true")
    args = ap.parse_args(argv)
    audit = build(args.zip, args.out_dir, args.team_manifest, not args.no_tokenizer_stats)
    print(json.dumps({"counts": audit["counts"], "exclusions": audit["exclusions"]["by_reason"],
                      "zero_pairwise_overlap": audit["checks"]["zero_pairwise_overlap"],
                      "reviewed_mismatch_verified": audit["reviewed_mismatch"]["verified"]}, indent=2))


if __name__ == "__main__":
    main()
