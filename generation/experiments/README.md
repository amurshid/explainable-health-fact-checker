# Extra experiments

Follow-up experiments on the explanation generator. REPORT.md sections 4.5 and 4.6 describe them and their results.
Choices were made on validation, the same 300 claims used to pick the repetition fix, and only the final candidates
were run on test.

| What | Where it was decided | Main result |
|---|---|---|
| Decoding: length penalty, beams, minimum length, earlier checkpoints | validation | Near its limit: best change +0.09 BERTScore |
| Prompt for the original Flan-T5 | validation, then test | "Summarize..." prompt: 87.60 on test; fine-tuned still +0.80 |
| No evidence / another claim's evidence | validation | Wrong evidence: −4.8 (fine-tuned), −2.6 (original); none: −0.4 |
| Learning rate 5e-5, 1e-4, 3e-4 | validation, then test | 3e-4 best: 88.60 on test (+0.20 over the main run) |
| Two more seeds (13, 7) | test | 88.37 ± 0.04 BERTScore across three seeds |
| Faithfulness (NLI) | test | Fine-tuned outputs contradict the evidence in 22% of claims, original 10% |
| @handles and #hashtags | all splits | In 2.2% of test inputs; kept as they are |

## Files

| Path | What it is |
|---|---|
| `run_experiments.py` | Generates and scores on validation or test, trains variants, prints the results table, paired comparisons |
| `faithfulness.py` | The NLI check (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) for every test run |
| `results/experiment_results.csv` | Every run: BERTScore and ROUGE precision, recall and F1, length, time |
| `results/paired_comparisons.csv`, `results/test_comparisons.json` | Paired changes with 95% article-bootstrap intervals |
| `results/faithfulness/` | Summary, paired changes and per-claim NLI scores for each test run |
| `results/training/` | Validation loss per epoch for the learning-rate and seed runs |
| `results/social_text_check.json` | How often handles and hashtags appear, and how the tokenizer splits them |
| `predictions/` | Test explanations from the extra seeds, the 3e-4 model and the re-prompted original model |

## Running them

From the repo root, after the main notebook has run (it prepares the data and saves the model to
`outputs/generation_runs/`). Outputs go to `outputs/generation/experiments/`.

```bash
X="python generation/experiments/run_experiments.py"
M=outputs/generation_runs/uzair_flant5_run/selected_model
FIX='{"no_repeat_ngram_size": 3}'
BASE="google/flan-t5-base --revision 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"

# decoding (validation subset is the default)
$X decode --name p1_lp0.7 --model $M --gen '{"no_repeat_ngram_size": 3, "length_penalty": 0.7}'
# evidence and prompt ablations
$X decode --name abl_ft_shuffled --model $M --gen "$FIX" --evidence shuffled
$X decode --name abl_pt_summarize --model $BASE --gen "$FIX" --prompt summarize
# learning rate and seeds
$X train --name lr3e-4 --lr 3e-4
$X train --name seed13 --lr 5e-5 --seed 13
$X decode --name test_seed13_finetuned_known_fix --model outputs/generation_runs/exp_seed13/selected_model --gen "$FIX" --split test --subset all
# results
$X table
$X compare --a p1_base --b p1_lp0.7
python generation/experiments/faithfulness.py
```

Each training run takes about 50 to 60 minutes on an 8 GB RTX 4070, a test generation about 20 minutes, and a
validation-subset run about 5 minutes.
