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

Following the instructor's guidance, each part of the project is trained and tested on gold inputs only, and the
parts are only chained together in the demo. All results here use my sentences from the correct (gold) article. I
also ran the model on Ahnaf's evidence files as a demo check (section 4.3); those runs are not part of the
evaluation, so their scores are not reported.

The epoch 1 against epoch 3 comparison, skipped at first to save GPU time, was later run on 300 validation claims
(section 4.5): 88.11 against 88.14 BERTScore F1.

I also ran more experiments (sections 4.5 and 4.6): decoding, prompt and evidence ablations, a learning-rate sweep, two more seeds, and an NLI faithfulness check. Three seeds give 88.37 ± 0.04 BERTScore F1, fine-tuning still beats the original model with its best prompt (+0.80), and a higher learning rate (3e-4) reaches 88.60. The faithfulness check shows the cost: fine-tuned explanations contradict the evidence about twice as often as the original model's (22% against 10%), mostly by restating false claims as fact.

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

I first skipped the check that compares validation BERTScore for epoch 1 and epoch 3, because on the full
validation set it needs about three GPU hours at the looping rate. With the repetition fix it's much cheaper, and
on the 300 validation claims epoch 1 scores 88.11 and epoch 3 88.14 (section 4.5). So the extra epochs lowered
the loss but barely changed the explanations.

### 4.3 Demo check on Ahnaf's evidence

The instructor asked that each part be trained and tested on gold inputs only, and that the parts use each other's
outputs only in the demo. So every result in this report uses my sentences from the correct (gold) article, and this
section is only a check that the parts fit together.

Ahnaf's retriever (repository commit `b9d9d39`) produced two files with three sentences for each of the 1,225 test
claims: `retrieved_test.jsonl`, from the article his retriever picked, and `gold_article_test.jsonl`, his sentences
from the correct article. He used my split file, and I checked that it assigns every claim to the same split. I ran
both files through the fine-tuned model with the repetition fix from section 4.4 (notebook step 5c). Every claim got
an explanation, none was empty or hit the length limit, and no prompt went over 512 tokens, so the model can take his
files as they are. Because these runs take another part's output as input, I don't report their scores. The outputs
are in `predictions/test_{pretrained,finetuned}_{retrieved,gold_article}_fix.jsonl`.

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

### 4.5 More experiments: decoding, prompts, evidence, learning rate and seeds

The main run used one configuration, so I tested how much each choice matters. Everything was decided on validation
(the same 300 claims used for the repetition fix), and only the final candidates were run on test. Code:
`experiments/run_experiments.py`; all rows are in `experiments/results/experiment_results.csv`, and paired test
comparisons in `experiments/results/test_comparisons.json`. All runs use the repetition fix.

**Decoding (fine-tuned model, validation, BERTScore F1).** The current setting scores 88.14. Length penalty 0.7
(shorter outputs) gives 88.23 (+0.09, CI +0.03 to +0.16), and 1.5 and 2.0 (longer) give 87.88 and 87.41. Eight beams
give 88.13 and forcing at least 20 tokens gives 88.06. The epoch 1 and epoch 2 checkpoints score 88.11 and 88.06.
Decoding is close to its limit for this model; longer outputs lose more precision than they gain in recall.

**Prompt (original Flan-T5, validation).** The fixed prompt scores 86.89. Removing the instruction line gives 86.58
(−0.31, CI −0.56 to −0.06). The instruction "Summarize what the evidence says about the claim." gives 87.45 (+0.56,
CI +0.33 to +0.80). On test that prompt gives the original model 87.60 BERTScore F1 and 19.54 ROUGE-L, so it's a
stronger baseline. The fine-tuned model still beats it: +0.80 BERTScore (CI +0.68 to +0.92, 63% of claims better) and
+5.56 ROUGE-L. The fine-tuned model was trained with the fixed prompt, so only the zero-shot model was prompt-tested.

**Evidence (validation).** To see how much each model uses the evidence, I gave it no evidence, or the evidence of a
different claim:

| Evidence given | Fine-tuned BERTScore F1 | Original BERTScore F1 |
|---|---|---|
| Its own evidence | 88.14 | 86.89 |
| None | 87.78 (−0.36, CI −0.62 to −0.13) | 86.65 (−0.24, CI −0.53 to +0.03) |
| Another claim's evidence | 83.32 (−4.82, CI −5.17 to −4.47) | 84.29 (−2.59, CI −2.95 to −2.24) |

Wrong evidence hurts the fine-tuned model about twice as much as the original one, so it does rely on the evidence.
But with no evidence at all it loses only a third of a point: the claim alone carries most of the score, because
many journalist explanations largely restate the claim.

**Learning rate (validation, checkpoint chosen by validation loss).**

| Learning rate | Validation loss | BERTScore F1 | ROUGE-L F1 |
|---|---:|---:|---:|
| 5e-5 (main run) | 2.4694 | 88.14 | 24.12 |
| 1e-4 | 2.4439 | 88.22 | 25.15 |
| 3e-4 | 2.4359 | 88.34 | 26.00 |

Higher learning rates help a little and consistently. The 3e-4 model, run once on test, scores 88.60 BERTScore F1,
35.30 ROUGE-1, 15.08 ROUGE-2 and 26.37 ROUGE-L: +0.20 BERTScore over the main run (CI +0.12 to +0.29) and +1.47 over
the original model. It is slightly less grounded in the evidence, though (section 4.6), so I kept the main run as the
reported model and list this as the tuned variant.

**Seeds (test).** Two more runs of the main recipe with seeds 13 and 7:

| Seed | BERTScore F1 | ROUGE-1 F1 | ROUGE-L F1 | Gain over original Flan-T5 (BERTScore, 95% CI) |
|---|---:|---:|---:|---|
| 42 (main run) | 88.40 | 33.75 | 25.10 | +1.26 (+1.13, +1.40) |
| 13 | 88.38 | 33.95 | 25.10 | +1.25 (+1.12, +1.39) |
| 7 | 88.32 | 33.88 | 24.94 | +1.19 (+1.06, +1.34) |
| Mean ± SD | 88.37 ± 0.04 | 33.86 ± 0.10 | 25.04 ± 0.09 | |

The spread between seeds is about 30 times smaller than the fine-tuning gain, so the result doesn't depend on a lucky
run.

**@handles and #hashtags.** The proposal planned a keep/remove/replace test for social-media text. For the generator
it isn't worth running: handles or hashtags appear in 2.2% of test inputs and 0.3% of journalist explanations, the
Flan-T5 tokenizer keeps them intact (`@CDCgov` becomes `@`, `CDC`, `gov` and decodes back unchanged), and fine-tuning
helps on those claims too (87.69 against 86.66). I kept them as they are (`experiments/results/social_text_check.json`).

### 4.6 Faithfulness: is each sentence supported by the evidence?

BERTScore and ROUGE compare with the journalist's wording, not with the evidence, so they can't tell when an
explanation states something the evidence doesn't support. To check that, an NLI model
(`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) reads the three evidence sentences the model was given and decides,
for each generated sentence, whether the evidence entails it, contradicts it, or neither. Per explanation I record the
mean entailment probability (support), whether every sentence is entailed, and whether any sentence is contradicted.
Code: `experiments/faithfulness.py`; results in `experiments/results/faithfulness/`.

| Test run (with the fix) | Support | Fully supported | Contradicts the evidence |
|---|---:|---:|---:|
| Original Flan-T5, my evidence | 62.6 | 59.4% | 10.0% |
| Original Flan-T5, "summarize" prompt | 57.2 | 57.4% | 10.3% |
| Fine-tuned, my evidence (seed 42) | 43.8 | 36.2% | 22.3% |
| Fine-tuned, seeds 13 and 7 | 44.1 / 43.9 | 36.9% / 36.1% | 21.3% / 22.2% |
| Fine-tuned, learning rate 3e-4 | 40.3 | 31.4% | 22.9% |
| Journalists' explanations | 23.0 | 13.8% | 14.4% |

Fine-tuning lowers support by 18.7 points (CI −21.2 to −15.9) and doubles the share of explanations that contradict
the evidence (+12.2 points, CI +9.7 to +14.8). Contradictions are most common for false and mixture claims (26% and
27%, against 19% for true). Two things drive this:

- The original model mostly copies an evidence sentence, which is trivially supported but isn't much of an
  explanation. The fine-tuned model writes like the journalists, who use facts from the whole article, not just three
  sentences. Their own explanations score only 23.0 support, so low support partly means "uses outside knowledge".
- The real problem is restating the claim. PolitiFact-style references often open with "X says Y", and the model
  learned to write the claim as a statement. For a false claim that reads as asserting a falsehood. For example, for
  claim 39800 it wrote "The Centers for Disease Control and Prevention (CDC) has advised young mothers to delay
  breastfeeding because studies show that it could make vaccines less effective", while the evidence says the CDC
  encourages breastfeeding and the study doesn't suggest delaying it.

The tuned learning rate makes this slightly worse. NLI models make mistakes too, so these numbers are estimates, but
the gap between the original and fine-tuned models is large and the same in all three seeds. Generating several
candidates and keeping the one the evidence supports best, judged by the same NLI check, would be the natural next
step.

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
| Ahnaf's evidence files (demo check only) | `retrieval/evidence/retrieved_test.jsonl` and `gold_article_test.jsonl` |
| Run records | `results/run_metadata.json`, `environment.json`, `smoke_check.json`, `training_record.json`, `epoch_timing.json`, `token_coverage_known_article.json`, `data_audit.json` |
| Repetition fix choice | `results/decoding_fix_selection.json` |
| Score tables | `results/aggregate_scores.csv`, `paired_comparisons.csv`, `summary_tables.md`, `retrieval_correct_vs_wrong_article.csv` |
| Plots | `results/loss_curve.png`, `f1_by_condition.png`, `retrieval_comparison.png` |
| Test predictions | `predictions/test_{pretrained,finetuned}_known[_fix].jsonl`; demo check: `test_{pretrained,finetuned}_{retrieved,gold_article}_fix.jsonl` |
| Final model | `outputs/generation_runs/uzair_flant5_run/selected_model/` (948 MB, not in git) |

Each prediction line has `claim_id`, `evidence_source`, `generated_explanation`, `reference`, `label`, and
precision, recall and F1 for all four metrics.
