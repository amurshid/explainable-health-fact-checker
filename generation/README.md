# Step 3: explanation generation

Uzair Dastagir Mohammed

I fine-tuned `google/flan-t5-base` (revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`) to write a short fact-check
explanation from a claim and three evidence sentences, using the journalists' explanations in PUBHEALTH as targets.
BERTScore F1 is the main metric and ROUGE-1/2/L the second one. The full write-up, with every table, is in
[REPORT.md](REPORT.md).

## Results

Test set, 1,225 claims, percentages averaged over claims. All rows use the same decoding (see below).

| Model | Evidence | BERTScore F1 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---|---:|---:|---:|---:|
| Fine-tuned | My sentences from the correct article | 88.40 | 33.75 | 13.87 | 25.10 |
| Fine-tuned | Ahnaf's sentences from the correct article | 88.34 | 33.58 | 13.86 | 24.87 |
| Fine-tuned | Ahnaf's retrieved sentences (full system) | 88.08 | 32.44 | 13.19 | 24.12 |
| Original Flan-T5 | My sentences from the correct article | 87.13 | 22.01 | 8.54 | 17.50 |
| Original Flan-T5 | Ahnaf's retrieved sentences | 87.03 | 21.55 | 8.20 | 17.06 |

- Fine-tuning helps with every kind of evidence. On the full system it adds 1.05 BERTScore points (95% CI 0.93 to 1.18)
  and 10.9 ROUGE-1 points over the original model given the same retrieved sentences.
- Retrieval costs the fine-tuned model 0.26 BERTScore points compared with the correct article. All of that comes from
  the 345 claims (28%) where the retriever picked the wrong article. On the other 880 the sentences, and the scores, are
  the same.
- Decoding is beam search with 4 beams, no sampling, up to 960 new tokens, plus `no_repeat_ngram_size=3`. Without that
  last setting, 28% of the fine-tuned outputs got stuck repeating a sentence, and fine-tuning looked worse than it is
  (BERTScore −1.11). I picked the setting on validation data only. REPORT.md has both sets of numbers.
- The intervals come from 2,000 bootstrap resamples over articles, so claims from the same article are drawn
  together.
- These metrics measure overlap with the journalist's text, not whether an explanation is true. REPORT.md section 5
  has examples where the model states something the evidence doesn't support.

## Running it

From the repo root, after the setup in the main README (`data/raw/PUBHEALTH.zip` in place):

```bash
cd generation
jupyter nbconvert --to notebook --execute uzair_flant5_explanations.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

or open the notebook and run all cells. It needs an NVIDIA GPU (I used an 8 GB laptop RTX 4070) and the `accelerate`
package, which the Hugging Face trainer uses. On Colab, put the repo in `MyDrive/uzair_pubhealth` and the first cell
installs the pinned versions.

The notebook finds the repo layout by itself:

- the split comes from `shared/splits/split_manifest.jsonl`;
- Ahnaf's evidence comes from `retrieval/evidence/retrieved_test.jsonl` and `gold_article_test.jsonl`;
- prepared data goes to `data/prepared/`, outputs to `outputs/generation/` and the trained model to
  `outputs/generation_runs/`, all of which git ignores.

Each step skips itself if its output already exists. From scratch, training takes a bit over an hour on my GPU and
the generation and scoring runs a few hours more. The trained model (948 MB) is too big for git; ask me for it.

## Files

| Path | What it is |
|---|---|
| `uzair_flant5_explanations.ipynb` | The whole workflow, with the outputs of my run |
| `prepare_pubhealth.py` | Reads the PUBHEALTH archive, cleans the text, applies the split and picks the evidence sentences |
| `pubhealth_common.py` | Text cleaning, sentence splitter, evidence selector and the prompt format |
| `explain_lib.py` | Dataset, generation, BERTScore and ROUGE scoring, the bootstrap, and `generate_explanation()` |
| `tools/build_notebook.py` | Builds the notebook from source |
| `tools/summarize_results.py`, `tools/plot_retrieval_comparison.py` | Print the result tables and draw the retrieval chart from `outputs/generation/` |
| `results/` | Score tables, paired comparisons, plots and run records copied from my run |
| `predictions/` | Every test explanation for each model and evidence source, with per-claim scores |
| `REPORT.md` | Full write-up: data, training, all results, examples and limitations |

To generate an explanation from your own code:

```python
import sys; sys.path.insert(0, "generation")
import explain_lib as E
E.generate_explanation(claim_id, claim, three_sentences,
                       model_dir="outputs/generation_runs/uzair_flant5_run/selected_model",
                       gen_kwargs=E.FIXED_GEN_KWARGS)
# -> {"claim_id", "status": "ok" or "missing_evidence", "generated_explanation", "evidence_provenance", ...}
```
