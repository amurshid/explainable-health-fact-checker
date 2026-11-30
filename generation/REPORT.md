# Run report: Flan-T5 explanation generator

Uzair Dastagir Mohammed

## Summary

Everything ran end to end on my laptop GPU (RTX 4070, 8 GB): data preparation, the smoke check, training, generation
on the test set, scoring and the example review. The notebook, `uzair_flant5_explanations.ipynb`,
runs with no failed cells.

With the decoding settings from the spec, fine-tuning made BERTScore worse by 1.11 points. The reason is that 28% of
the fine-tuned outputs got stuck repeating a sentence until they hit the length limit. Blocking repeated three-word
sequences (`no_repeat_ngram_size=3`, chosen on validation data) fixed that. With the fix applied to both models, the
fine-tuned model is better on every metric: BERTScore F1 88.40 against 87.13 (+1.26, 95% CI +1.13 to +1.40) and
ROUGE-1 F1 33.75 against 22.01.

I also ran the model on Ahnaf's retrieved evidence (section 4.3). With the sentences from the article his retriever
picked, BERTScore F1 is 88.08, 0.26 points below his sentences from the correct article (88.34). The whole loss comes
from the 28% of claims where the retriever picked the wrong article. On the same retrieved evidence, the fine-tuned
model is 1.05 BERTScore points above the original Flan-T5.

One optional check is still open: comparing epoch 1 with epoch 3 on validation, which I skipped to save GPU time
(section 4.2).

All numbers below come from the files the run saved. The full tables, printed by `tools/summarize_results.py`, are
in `results/summary_tables.md`.

## 1. Data

`prepare_pubhealth.py` reads the three TSV files inside the original `PUBHEALTH.zip` (sha256 `3f0a5541…27fc3a`,
left unchanged). The counts match the reference numbers in the spec exactly.

| File | Rows | true | false | mixture | unproven |
|---|---:|---:|---:|---:|---:|
| train.jsonl | 8,745 | 4,528 | 2,689 | 1,284 | 244 |
| validation.jsonl | 972 | 504 | 298 | 143 | 27 |
| test.jsonl (cleaned `dev.tsv`) | 1,225 | 636 | 382 | 166 | 41 |
| Total | 10,942 | 5,668 | 3,369 | 1,593 | 312 |

Some records in the TSV files run over several lines. `train.tsv` has 9,814 records over 9,832 lines and `dev.tsv`
has 1,227 records over 1,240 lines. Two dev records only parsed with a plain tab split.

99 rows were excluded, each with its reason in `excluded_rows.jsonl`:

- 11 records that couldn't be parsed (10 in train, 1 in dev).
- 4 train rows in two duplicate groups whose copies disagree (IDs 8869/8870 and 8890/8891). Since there's no way to
  tell which copy is right, both groups were dropped.
- Dev claim 11514, whose claim is about a Merck painkiller while the article and explanation are about climate
  investment. The claim and article share no content words.
- 83 training rows that overlapped the test set: 82 shared the article and 34 the explanation.

After that, no ID, claim, article or explanation appears in more than one split (compared after normalizing case,
quotes and whitespace). IDs are unique and every label is valid. Validation is the first fold of
`StratifiedGroupKFold(10, shuffle=True, random_state=42)` over 9,531 groups of rows that share an article or
explanation. I froze the split with scikit-learn 1.8.0 and NumPy 2.4.3, the versions the reference audit used. In
130 of the 1,225 test claims the whole reference explanation appears word for word in the article, which matches the
spec. A simple check for explanations whose "we rate this..." phrase disagrees with the label found nothing. Near
duplicates with different wording, and whether the labels themselves are right, weren't checked.

Evidence comes from each claim's own article, using the selector described in `pubhealth_common.py`. Every
validation and test claim gets three sentences; 5 training claims get two or fewer.

Token counts with the Flan-T5 tokenizer, before any cutting:

| Split | Input tokens, median / p95 / p99 / max | Inputs over 512 | Target tokens, median / p95 / p99 / max | Targets over 960 |
|---|---|---:|---|---:|
| train | 150 / 278 / 403 / 798 | 30 | 54 / 377 / 546 / 943 | 0 |
| validation | 149 / 275 / 347 / 511 | 0 | 53 / 340 / 481 / 755 | 0 |
| test | 148 / 260 / 372 / 642 | 2 | 54 / 355 / 576 / 857 | 0 |

The reference audit's selector had 28 train and 3 test prompts over 512 tokens; mine has 30 and 2. The target
numbers match the spec exactly.

## 2. Setup and training

I ran it on an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB, BF16 supported) under Windows 11 with Python 3.13.5, torch
2.14.1+cu126, transformers 4.57.6, tokenizers 0.22.2, accelerate 1.15.0, sentencepiece 0.2.2, bert-score 0.3.13 and
rouge-score 0.1.2. This was my existing Anaconda environment, so three versions differ slightly from the pins:
transformers 4.57.6 instead of 4.57.1, accelerate 1.15.0 instead of 1.11.0 and sentencepiece 0.2.2 instead of 0.2.1.
On Colab the notebook installs the exact pinned versions.

The model is `google/flan-t5-base` at revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`. All 247,577,856
parameters were trained.

The smoke check passed with the planned batch setting (2 per step, 8 accumulation steps). The decoded input and
target looked right. Padding two labels of 179 and 144 tokens gave 35 masked positions, as it should. The two longest
training examples (512 input and 943 target tokens) ran forward and backward together with a loss of 3.63 and 2.25 GiB
peak memory. One real optimizer step through `Seq2SeqTrainer` gave a loss of 3.25, changed the weights and peaked at
4.75 GiB. One generation took 2.3 seconds. The smaller fallback batch wasn't needed.

The training run started from a fresh model with seed 42, BF16, gradient checkpointing, 16 examples per update,
learning rate 5e-5 with 5% warmup and linear decay, at most 3 epochs, and early stopping after one epoch without
improvement in validation loss.

| Epoch | Step | Validation loss | Mean train loss | Train s | Eval s | Save s | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 547 | 2.5034 | 2.8070 | 1,013 | 24.6 | 3.9 | 5.01 |
| 2 | 1,094 | 2.4748 | 2.6869 | 1,470 | 25.2 | 2.8 | 5.03 |
| 3 | 1,641 | 2.4694 | 2.6390 | 1,533 | 24.2 | 4.0 | 4.99 |

Validation loss went down every epoch, so all three ran and epoch 3 (checkpoint-1641) was kept. All three checkpoints
were saved. The whole `trainer.train()` call took 4,102 seconds (68 minutes), including evaluation, saving and
reloading the best checkpoint. "Train s" counts only the training steps.

Epochs 2 and 3 took 45 to 50% longer than epoch 1 for the same amount of work. The likely cause is a Windows GPU
memory problem I only found later (section 6). It affects the timings, not the losses or which checkpoint was kept.

The final model and tokenizer are in `outputs/generation_runs/uzair_flant5_run/selected_model/` (not in git), and
the loss curve is
`results/loss_curve.png`.

## 3. Generation

Every condition uses the same decoding: `do_sample=False, num_beams=4, length_penalty=1.0, max_new_tokens=960`, with
the model in eval mode, special tokens skipped, and 4 prompts per batch sorted by length.

| Test condition (evidence from the claim's own article) | n | Seconds | Examples/s | Tokens/s | Median tokens | Empty | Hit the 960 limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Flan-T5-base | 1,225 | 651 | 1.88 | 77 | 23 | 0 | 5 |
| Fine-tuned (epoch 3) | 1,225 | 7,279 | 0.17 | 57 | 44 | 0 | 345 |

I generated the original model's outputs twice, once with batches of 16 and once with batches of 4. All 1,225 outputs
were identical, so batch size doesn't change the results.

## 4. Results

BERTScore F1, averaged over claims, is the main metric. It uses roberta-large, layer 17, no IDF weighting and no
baseline rescaling (scorer hash `roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer`; the
0.3.13 package reports itself as 0.3.12). Texts longer than the scorer's 512 tokens get clipped: 16 references, 10
outputs from the original model and 400 from the fine-tuned one. ROUGE uses stemming on the full text. An empty output
would score zero, but there weren't any. All values are percentages.

### 4.1 Does fine-tuning help? (same 1,225 test prompts, spec decoding)

Averaged over claims (this is the same as weighting each label by its size):

| Metric | Original P / R / F1 | Fine-tuned P / R / F1 |
|---|---|---|
| BERTScore | 88.68 / 85.32 / 86.92 | 85.35 / 86.46 / 85.81 |
| ROUGE-1 | 45.36 / 20.52 / 22.03 | 31.96 / 32.77 / 25.97 |
| ROUGE-2 | 17.80 / 8.26 / 8.45 | 13.79 / 13.25 / 10.62 |
| ROUGE-L | 36.18 / 16.58 / 17.47 | 25.29 / 27.13 / 20.61 |

Change in F1 on the same claims, fine-tuned minus original. The 95% intervals come from 2,000 bootstrap resamples of
articles, so claims from the same article are drawn together.

| Metric | Change | 95% CI | Claims improved |
|---|---:|---|---:|
| BERTScore | −1.11 | −1.37 to −0.85 | 49.6% |
| ROUGE-1 | +3.95 | +2.98 to +4.90 | 62.9% |
| ROUGE-2 | +2.17 | +1.46 to +2.84 | 51.6% |
| ROUGE-L | +3.14 | +2.29 to +3.93 | 61.0% |

ROUGE pooled over the whole test set (P / R / F1):

| Metric | Original | Fine-tuned |
|---|---|---|
| ROUGE-1 | 31.93 / 11.96 / 17.40 | 8.61 / 27.73 / 13.14 |
| ROUGE-2 | 13.21 / 4.84 / 7.09 | 2.83 / 9.20 / 4.33 |
| ROUGE-L | 24.86 / 9.31 / 13.55 | 7.16 / 23.07 / 10.93 |

F1 averaged across the four labels, each label counting equally:

| Metric | Original | Fine-tuned |
|---|---:|---:|
| BERTScore | 86.52 | 84.38 |
| ROUGE-1 | 21.06 | 21.79 |
| ROUGE-2 | 7.67 | 8.72 |
| ROUGE-L | 16.57 | 17.64 |

BERTScore F1 by label:

| Condition | true (n=636) | false (n=382) | mixture (n=166) | unproven (n=41) |
|---|---:|---:|---:|---:|
| Original | 87.58 | 86.31 | 85.95 | 86.22 |
| Fine-tuned | 88.21 | 83.51 | 82.54 | 83.25 |

Fine-tuning clearly taught the model what the journalists' explanations look like. Recall goes up on every metric
(ROUGE-1 recall from 20.5 to 32.8), the outputs get longer (median 44 tokens against 23), and they copy less from the
evidence: the share of 4-word sequences taken from the evidence drops from 48.7% to 22.2%, and outputs that are
mostly copied drop from 35.0% to 12.4%.

The problem is that 345 of the 1,225 fine-tuned outputs (28.2%) never stop and run all the way to 960 tokens. In 96.8%
of those, one sentence repeats three or more times. Some references use a "What's true: … What's false: …" layout,
the model picked that up, and it gets stuck on the last line. The loops depend on the label: 54.8% of mixture claims,
39.0% of false, 39.0% of unproven and 14.0% of true. That's why fine-tuning improves BERTScore on true claims and
lowers it on the other three. The looping outputs average only 78.75 BERTScore F1, and when ROUGE is pooled over the
whole set their length swamps the precision.

As a check after the fact (`results/diagnostic_uncapped_subset_paired.json`), I looked only at the 880 claims
where the fine-tuned output ended normally. On those, fine-tuning improves every F1:

| Metric | Change in F1 | 95% CI |
|---|---:|---|
| BERTScore | +1.03 | +0.80 to +1.27 |
| ROUGE-1 | +7.98 | +6.97 to +9.00 |
| ROUGE-2 | +4.56 | +3.71 to +5.40 |
| ROUGE-L | +5.99 | +5.08 to +6.93 |

This subset is picked based on how the fine-tuned model behaved, so it's biased in its favor. It shows where the
problem is, but it can't stand in for the full comparison.

So with the spec's decoding, fine-tuning gives a real gain in ROUGE but loses 1.1 points of BERTScore, because more
than a quarter of its outputs loop. That points to a decoding fix rather than a training one, which section 4.4 tests.

### 4.2 Did more than one epoch help?

Validation loss went 2.5034, 2.4748, 2.4694: down 0.0286 after epoch 2 and another 0.0055 after epoch 3. Early
stopping never kicked in. More epochs helped, but each one less than the last, and a fourth would probably add very
little.

I didn't run the optional check that compares validation BERTScore for epoch 1 and epoch 3. It needs 2 × 972 beam
search runs, about three GPU hours at the looping rate seen here. `UZAIR_VALIDATION_GEN=1` turns it on, and the epoch 1
checkpoint is still saved. Loss and generation scores measure different things, so the loss alone can't tell whether
epoch 3 loops more or less than epoch 1.

### 4.3 What happens with Ahnaf's retrieved evidence?

Ahnaf's retriever (repository commit `b9d9d39`) produced two files with three sentences for each of the 1,225 test
claims. `retrieved_test.jsonl` has sentences from the article his retriever picked, which is the full system.
`gold_article_test.jsonl` has his sentences from the correct article. He used my split file, and I checked that it
assigns every claim to the same split. His retriever picked the correct article for 880 of the 1,225 claims (71.8%).

I ran both files through the same fine-tuned model with the repetition fix from section 4.4 (notebook step 5c), so
only the evidence differs from my known-article run. As a baseline, the original Flan-T5 ran on both files with the
same settings. No output was empty, hit the length limit, or had a prompt over 512 tokens.

| Evidence (fine-tuned + fix, n = 1,225) | BERTScore P / R / F1 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---|---:|---:|---:|
| My selector, correct article | 89.52 / 87.36 / 88.40 | 33.75 | 13.87 | 25.10 |
| Ahnaf's sentences, correct article | 89.43 / 87.34 / 88.34 | 33.58 | 13.86 | 24.87 |
| Ahnaf's sentences, retrieved article | 89.14 / 87.11 / 88.08 | 32.44 | 13.19 | 24.12 |
| Original Flan-T5 + fix, my selector | 89.11 / 85.33 / 87.13 | 22.01 | 8.54 | 17.50 |
| Original Flan-T5 + fix, Ahnaf's correct article | 89.11 / 85.34 / 87.14 | 22.12 | 8.53 | 17.53 |
| Original Flan-T5 + fix, Ahnaf's retrieved article | 88.99 / 85.24 / 87.03 | 21.55 | 8.20 | 17.06 |

Pooled over the test set, ROUGE-1 / ROUGE-2 / ROUGE-L F1 are 33.12 / 12.43 / 21.74 with my selector, 33.13 / 12.57 /
21.65 with Ahnaf's correct-article sentences, and 31.50 / 11.24 / 20.63 with his retrieved sentences.

Changes in F1 on the same claims (95% article-bootstrap CI):

| Comparison | BERTScore | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Retrieved vs Ahnaf's correct article | −0.26 (−0.33, −0.18) | −1.14 (−1.54, −0.75) | −0.66 (−0.96, −0.37) | −0.76 (−1.10, −0.42) |
| Retrieved vs my selector | −0.31 (−0.43, −0.20) | −1.31 (−1.99, −0.70) | −0.68 (−1.25, −0.10) | −0.98 (−1.59, −0.42) |
| Ahnaf's correct article vs my selector | −0.06 (−0.14, +0.03) | −0.18 (−0.76, +0.40) | −0.02 (−0.55, +0.54) | −0.23 (−0.74, +0.31) |
| Fine-tuning effect, retrieved evidence (full system vs original Flan-T5) | +1.05 (+0.93, +1.18) | +10.89 (+10.15, +11.70) | +4.99 (+4.45, +5.56) | +7.05 (+6.40, +7.73) |
| Fine-tuning effect, Ahnaf's correct article | +1.20 (+1.08, +1.33) | +11.46 (+10.69, +12.32) | +5.32 (+4.77, +5.92) | +7.35 (+6.69, +8.04) |
| Original Flan-T5: retrieved vs my selector | −0.10 (−0.24, +0.01) | −0.46 (−1.09, +0.14) | −0.33 (−0.85, +0.23) | −0.43 (−1.00, +0.13) |

Split by whether the retriever found the right article (`results/retrieval_correct_vs_wrong_article.csv`):

| Retriever result | Claims | BERTScore F1, retrieved / correct article | ROUGE-L F1, retrieved / correct article |
|---|---:|---|---|
| Correct article | 880 | 88.38 / 88.38 | 25.20 / 25.20 |
| Wrong article | 345 | 87.32 / 88.23 | 21.34 / 24.03 |

Ahnaf's sentence choice and mine work equally well when both use the correct article: the differences are tiny and
none is statistically clear. The cost comes from the wrong article picks. On the 345 claims where the retriever
picked the wrong article, BERTScore F1 drops by 0.9 points and ROUGE-L by 2.7. On the 880 where it picked the right
one, the evidence and the scores are the same as with the correct article. Averaged over the whole test set that's a
loss of 0.26 BERTScore points. Given the same retrieved evidence, the fine-tuned model beats the original Flan-T5 by
1.05 BERTScore and 10.9 ROUGE-1 points (67% of claims better), against 1.20 to 1.26 with correct evidence, so the
full system keeps most of the fine-tuning gain. The original model hardly reacts to the evidence source (−0.10, not
statistically clear), because its short outputs mostly restate the claim or copy a sentence. The fine-tuned model
uses the evidence more, so it gains more from good evidence and loses more from bad. Even with the wrong article, the model scores fairly well, probably because
the retrieved article is usually on a similar topic and many explanations follow a similar pattern. That also means
these metrics don't fully show how wrong an explanation built on the wrong article can be.

I only ran these with the repetition fix. `UZAIR_UPSTREAM_SPEC=1` adds the spec-decoding runs, at about two hours
per file. Ahnaf's train and validation files would allow retraining on his sentences, which wasn't required.

### 4.4 Fixing the repetition loops

I wanted to see whether one decoding setting, picked on validation data, could stop the loops. Only that one setting
changes. Beam size, sampling, length penalty, the 960-token limit, the prompt and the checkpoint all stay the same.

I compared four options on a fixed random set of 300 validation claims (`random.Random(42)`), using the epoch 3 model.
The rule was set before looking at results: highest mean BERTScore F1 wins, fewer outputs hitting the limit breaks a
tie. The test set wasn't used. The choice and the 300 IDs are saved in `results/decoding_fix_selection.json`.

| Option | BERTScore P / R / F1 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Hit the limit | Median tokens | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| No change | 83.74 / 86.07 / 84.78 | 23.38 | 9.41 | 17.87 | 107 | 72.5 | 1,783 |
| `no_repeat_ngram_size=3` | 89.04 / 87.32 / 88.14 | 34.16 | 13.96 | 24.12 | 0 | 43 | 293 |
| `no_repeat_ngram_size=4` | 88.88 / 87.30 / 88.05 | 34.07 | 14.07 | 24.37 | 0 | 45.5 | 333 |
| `repetition_penalty=1.2` | 84.27 / 86.23 / 85.14 | 24.04 | 9.51 | 18.16 | 99 | 62.5 | 1,720 |

`no_repeat_ngram_size=3` won, 3.36 BERTScore points above no change (CI +2.93 to +3.82). The 4-word version is
practically the same. A repetition penalty of 1.2 barely helped: 99 of 300 outputs still looped.

I then used it for both models on the 1,225 test claims (averaged over claims, P / R / F1):

| Metric | Original + fix | Fine-tuned + fix |
|---|---|---|
| BERTScore | 89.11 / 85.33 / 87.13 | 89.52 / 87.36 / 88.40 |
| ROUGE-1 | 47.59 / 19.13 / 22.01 | 47.17 / 31.44 / 33.75 |
| ROUGE-2 | 19.51 / 7.52 / 8.54 | 20.29 / 12.98 / 13.87 |
| ROUGE-L | 38.21 / 15.31 / 17.50 | 35.18 / 23.65 / 25.10 |

ROUGE F1 pooled over the test set, with the fix:

| Metric | Original + fix | Fine-tuned + fix |
|---|---:|---:|
| ROUGE-1 | 17.04 | 33.12 |
| ROUGE-2 | 7.02 | 12.43 |
| ROUGE-L | 13.32 | 21.74 |

BERTScore F1 averaged across the four labels with the fix: 86.75 for the original model, 87.81 for the fine-tuned one.
By label:

| Condition | true | false | mixture | unproven |
|---|---:|---:|---:|---:|
| Original + fix | 87.71 | 86.66 | 86.15 | 86.49 |
| Fine-tuned + fix | 89.36 | 87.42 | 87.24 | 87.20 |

The fine-tuned model now beats the original on all four labels. With the fix, neither model produced an empty
output or hit the limit. The fine-tuned model's outputs had a median of 38 tokens and a maximum of 333, at 1.12
examples per second. The original model's had a median of 22 and a maximum of 189, at 3.41 per second. No output was
long enough to be clipped by BERTScore.

Changes in F1 on the same claims (95% article-bootstrap CI):

| Comparison | BERTScore | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Fine-tuning, both with the fix | +1.26 (+1.13, +1.40), 70.3% of claims better | +11.74 (+10.94, +12.58) | +5.33 (+4.74, +5.93) | +7.60 (+6.94, +8.30) |
| The fix, fine-tuned model | +2.58 (+2.37, +2.81) | +7.78 (+7.01, +8.60) | +3.25 (+2.79, +3.73) | +4.49 (+3.92, +5.08) |
| The fix, original model | +0.22 (+0.15, +0.29) | −0.02 (−0.30, +0.26) | +0.08 (−0.15, +0.31) | +0.03 (−0.22, +0.27) |

So the negative result in 4.1 was a decoding problem, not something wrong with what the model learned. Once repeated
three-word sequences are blocked, fine-tuning gives a clear and consistent gain. Recall goes up (BERTScore recall
85.3 to 87.4, ROUGE-1 recall 19.1 to 31.4) and precision holds. The original model hardly changes because it rarely
looped in the first place.

There are some catches:

1. I chose this fix after seeing the first test run. The choice was made on validation data, but it's still a change
   from the spec's decoding, so the spec-decoding results in 4.1 remain the official numbers.
2. Blocking repeats also breaks legitimate repeats when the model copies from the evidence. In claim 18506, "$1,800"
   came out as "1,800", a quoted phrase was re-capitalized, and "uncompensated" was misspelled as "uncomppensated".
3. With the fix the fine-tuned model copies more from the evidence: 32.9% of its 4-word sequences come from the
   evidence, against 22.2% with the spec decoding. Part of the gain comes from copying.

## 5. Examples (`results/qualitative_review.json`)

I picked three test claims whose reference isn't copied word for word from the article. The notebook shows the claim,
evidence, reference and outputs side by side.

The best case is claim 21739 (false, BERTScore F1 0.99). The fine-tuned output, "Lois Kolkhorst says $500 billion in
Medicare cuts are coming.", matches the reference exactly. Every word is backed by the evidence apart from the first
name "Lois", which comes from the claim. It's not much of a win, though. The PolitiFact reference here just restates
the claim, so the score rewards copying that house style rather than explaining anything. The original model copied
evidence sentence 3, list number included ("1. …").

The middle case is claim 18506 (false, BERTScore F1 0.87). The fine-tuned output strings the three evidence sentences
together word for word, so every term is backed by the evidence because it's a copy. It matches the reference's first
sentence but drops its verdict and hedges ("worthy of skepticism", "estimates reached using a previous estimate", "no
post-2009 estimates"). The uncertainty the prompt asks for is lost.

The worst case is claim 34307 (unproven, BERTScore F1 0.73). The output turns into "Blue Buffalo Dog Food Contaminated
Dog Food Contaminated …" until it hits the limit. The evidence does contain the key point, that Blue Buffalo called the
allegations "baseless" and that it all came from a single lawsuit, but the model never says it. Worse, "contaminated"
states as fact the very thing the evidence disputes. The original model just restated the claim, which scores higher.
With the fix the output becomes "Blue Buffalo Dog Food Contaminated with Lead" (BERTScore F1 0.87). The loop is gone,
but it still claims contamination that the evidence calls baseless. The fix stops repetition; it doesn't stop made-up
claims.

Copying also inflates the scores. On the 130 test claims whose reference appears word for word in the article, both
models score higher than on the rest:

| Condition | BERTScore F1, word-for-word subset vs rest | ROUGE-L F1, word-for-word subset vs rest |
|---|---|---|
| Original | 88.5 vs 86.7 | 28.9 vs 16.1 |
| Fine-tuned | 86.8 vs 85.7 | 26.9 vs 19.9 |

So part of every score reflects text overlap rather than how good the explanation is.

## 6. Problems during the run and changes from the spec

1. Smoke check warmup. With a single optimizer step, `warmup_ratio=0.05` rounds to one warmup step, so the learning
   rate would be 0 and nothing would change. The first smoke check caught this, so the smoke step uses no warmup. The
   real training run uses 0.05 as specified.
2. GPU memory spilling on Windows. The first test generation used batches of 16. PyTorch reserved more memory than
   the GPU had free (6.4 GB reserved for 2.6 GB in use), and instead of an out-of-memory error, the Windows driver
   quietly moved the extra into system RAM. Beam search got about 9 times slower: 275 seconds for a batch that takes
   30.5 seconds normally. The notebook now caps PyTorch at the free memory with
   `torch.cuda.set_per_process_memory_fraction` (0.80 here) and generates 4 prompts at a time. The slow attempt's files
   are in my local run folder (not uploaded). I regenerated the original model's outputs with
   the final settings and they were identical. I stopped and restarted the run twice because of this; finished steps
   were reused from their saved files, and training wasn't repeated.
3. The optional validation comparison of epochs is off by default to save about three GPU hours (section 4.2).
4. The repetition fix (section 4.4) runs by default as step 5b of the notebook; `UZAIR_DECODING_FIX=0` skips it. In
   the small pipeline test only, checkpoints skip the optimizer state (`save_only_model=True`), after one test run
   filled the disk.
5. Disk space. The three full checkpoints take 2.8 GB each and the final model 0.95 GB. In the repo they go to
   `outputs/generation_runs/`, which git ignores. The checkpoints are only needed for the epoch 1 comparison.

## 7. Files

All paths are inside `generation/` unless they start with another top-level folder.

| What | Where |
|---|---|
| Notebook, with the outputs of my run | `uzair_flant5_explanations.ipynb` |
| Data preparation | `prepare_pubhealth.py`, with the shared text code in `pubhealth_common.py` |
| Training, scoring and inference code | `explain_lib.py`, including `generate_explanation(claim_id, claim, evidence, model_dir=...)` |
| Split | `shared/splits/split_manifest.jsonl` (the prepared data is rebuilt from it in `data/prepared/`, git-ignored) |
| Ahnaf's evidence files | `retrieval/evidence/retrieved_test.jsonl` and `gold_article_test.jsonl` |
| Run records | `results/run_metadata.json`, `environment.json`, `smoke_check.json`, `training_record.json`, `epoch_timing.json`, `token_coverage_known_article.json`, `data_audit.json` |
| Repetition fix choice | `results/decoding_fix_selection.json` |
| Score tables | `results/aggregate_scores.csv`, `paired_comparisons.csv`, `summary_tables.md`, `retrieval_correct_vs_wrong_article.csv` |
| Plots | `results/loss_curve.png`, `f1_by_condition.png`, `retrieval_comparison.png` |
| Test predictions | `predictions/test_{pretrained,finetuned}_known[_fix].jsonl` and `test_{pretrained,finetuned}_{retrieved,gold_article}_fix.jsonl` |
| Final model | `outputs/generation_runs/uzair_flant5_run/selected_model/` (948 MB, not in git) |

Each prediction line has `claim_id`, `evidence_source`, `generated_explanation`, `reference`, `label`, and
precision, recall and F1 for all four metrics.
