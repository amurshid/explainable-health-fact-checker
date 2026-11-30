## Environment

- gpu: NVIDIA GeForce RTX 4070 Laptop GPU
- gpu_total_memory_gib: 8.0
- bf16_native: True
- python: 3.13.5
- torch: 2.14.1+cu126
- cuda: 12.6
- transformers: 4.57.6
- tokenizers: 0.22.2
- accelerate: 1.15.0
- sentencepiece: 0.2.2
- scikit-learn: 1.6.1
- bert-score: 0.3.13
- rouge-score: 0.1.2
- numpy: 2.1.3
- pin_deviations: {'transformers': '4.57.6', 'accelerate': '1.15.0', 'sentencepiece': '0.2.2', 'scikit-learn': '1.6.1'}

## Smoke check

- status: passed
- batch_settings: {'per_device_train_batch_size': 2, 'gradient_accumulation_steps': 8, 'per_device_eval_batch_size': 2}
- worst_case_batches: [{'shapes': {'input_ids': [2, 512], 'attention_mask': [2, 512], 'labels': [2, 943], 'decoder_input_ids': [2, 943]}, 'loss': 3.630850076675415}]
- worst_case_peak_mem_gib: 2.2548131942749023
- one_update_train_loss: 3.247422933578491
- parameters_changed: True
- one_update_peak_mem_gib: 4.753265857696533
- oom_fallbacks: None
- one_generation: {'claim_id': '9851', 'text': 'The story did a good job of explaining that neither of the two approaches compared were new and that the point of the study was to determine how the two sites compare in terms of their use. The underlying weakness of the study, that it is not a controlled trial, may mean that the patients who had the wrist approach had something else about them that helped to reduce risk.', 'capped': False, 'seconds': 2.3102855999895837}

## Training

- parameters_total: 247577856
- parameters_trainable: 247577856
- batch_settings: {'per_device_train_batch_size': 2, 'gradient_accumulation_steps': 8, 'per_device_eval_batch_size': 2}
- effective_batch: 16
- bf16: True
- epochs_completed: 3
- max_epochs: 3
- stopped_early: False
- global_steps: 1641
- best_epoch: 3
- best_eval_loss: 2.469365119934082
- best_checkpoint: C:\Users\uzair\NLP\runs\uzair_flant5_run\checkpoint-1641
- resumed_from: None
- wall_seconds_trainer_train: 4102.332791499997
- train_runtime_reported: 4102.0731

| Epoch | Step | Validation loss | Mean logged train loss | Train s | Eval s | Save s | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 547 | 2.5034 | 2.8070 | 1012.9 | 24.6 | 3.9 | 5.01 |
| 2 | 1094 | 2.4748 | 2.6869 | 1469.8 | 25.2 | 2.8 | 5.03 |
| 3 | 1641 | 2.4694 | 2.6390 | 1533.5 | 24.2 | 4.0 | 4.99 |

## Generation

| Condition | n | seconds | ex/s | tok/s | median tok | max tok | blank | length-capped | batch | OOM splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_finetuned_gold_article_fix | 1225 | 1162 | 1.05 | 61 | 38 | 440 | 0 | 0 | 4 | 0 |
| test_finetuned_known | 1225 | 7279 | 0.17 | 57 | 44 | 960 | 0 | 345 | 4 | 0 |
| test_finetuned_known_fix | 1225 | 1090 | 1.12 | 64 | 38 | 333 | 0 | 0 | 4 | 0 |
| test_finetuned_retrieved_fix | 1225 | 1203 | 1.02 | 60 | 39 | 440 | 0 | 0 | 4 | 0 |
| test_pretrained_gold_article_fix | 1225 | 395 | 3.10 | 88 | 23 | 201 | 0 | 0 | 4 | 0 |
| test_pretrained_known | 1225 | 651 | 1.88 | 77 | 23 | 960 | 0 | 5 | 4 | 0 |
| test_pretrained_known_fix | 1225 | 359 | 3.41 | 95 | 22 | 189 | 0 | 0 | 4 | 0 |
| test_pretrained_retrieved_fix | 1225 | 394 | 3.11 | 86 | 22 | 201 | 0 | 0 | 4 | 0 |
| valsub_finetuned_baseline | 300 | 1783 | 0.17 | 71 | 72 | 960 | 0 | 107 | 4 | 0 |
| valsub_finetuned_nrng3 | 300 | 293 | 1.02 | 66 | 43 | 275 | 0 | 0 | 4 | 0 |
| valsub_finetuned_nrng4 | 300 | 333 | 0.90 | 63 | 46 | 383 | 0 | 0 | 4 | 0 |
| valsub_finetuned_reppen1p2 | 300 | 1720 | 0.17 | 67 | 62 | 960 | 0 | 99 | 4 | 0 |

## Scores (percent; precision / recall / F1)


### macro_over_claims (= support_weighted_over_labels)

| Condition | Metric | n | P | R | F1 |
|---|---|---:|---:|---:|---:|
| test_pretrained_known | bertscore | 1225 | 88.68 | 85.32 | 86.92 |
| test_pretrained_known | rouge1 | 1225 | 45.36 | 20.52 | 22.03 |
| test_pretrained_known | rouge2 | 1225 | 17.80 | 8.26 | 8.45 |
| test_pretrained_known | rougeL | 1225 | 36.18 | 16.58 | 17.47 |
| test_finetuned_known | bertscore | 1225 | 85.35 | 86.46 | 85.81 |
| test_finetuned_known | rouge1 | 1225 | 31.96 | 32.77 | 25.97 |
| test_finetuned_known | rouge2 | 1225 | 13.79 | 13.25 | 10.62 |
| test_finetuned_known | rougeL | 1225 | 25.29 | 27.13 | 20.61 |
| valsub_finetuned_baseline | bertscore | 300 | 83.74 | 86.07 | 84.78 |
| valsub_finetuned_baseline | rouge1 | 300 | 26.60 | 35.34 | 23.38 |
| valsub_finetuned_baseline | rouge2 | 300 | 11.08 | 13.98 | 9.41 |
| valsub_finetuned_baseline | rougeL | 300 | 20.03 | 28.79 | 17.87 |
| valsub_finetuned_nrng3 | bertscore | 300 | 89.04 | 87.32 | 88.14 |
| valsub_finetuned_nrng3 | rouge1 | 300 | 45.63 | 33.86 | 34.16 |
| valsub_finetuned_nrng3 | rouge2 | 300 | 19.25 | 13.80 | 13.96 |
| valsub_finetuned_nrng3 | rougeL | 300 | 32.20 | 24.16 | 24.12 |
| valsub_finetuned_nrng4 | bertscore | 300 | 88.88 | 87.30 | 88.05 |
| valsub_finetuned_nrng4 | rouge1 | 300 | 44.40 | 34.49 | 34.07 |
| valsub_finetuned_nrng4 | rouge2 | 300 | 18.87 | 14.19 | 14.07 |
| valsub_finetuned_nrng4 | rougeL | 300 | 31.67 | 24.96 | 24.37 |
| valsub_finetuned_reppen1p2 | bertscore | 300 | 84.27 | 86.23 | 85.14 |
| valsub_finetuned_reppen1p2 | rouge1 | 300 | 27.97 | 35.33 | 24.04 |
| valsub_finetuned_reppen1p2 | rouge2 | 300 | 11.37 | 14.07 | 9.51 |
| valsub_finetuned_reppen1p2 | rougeL | 300 | 20.78 | 28.47 | 18.16 |
| test_pretrained_known_fix | bertscore | 1225 | 89.11 | 85.33 | 87.13 |
| test_pretrained_known_fix | rouge1 | 1225 | 47.59 | 19.13 | 22.01 |
| test_pretrained_known_fix | rouge2 | 1225 | 19.51 | 7.52 | 8.54 |
| test_pretrained_known_fix | rougeL | 1225 | 38.21 | 15.31 | 17.50 |
| test_finetuned_known_fix | bertscore | 1225 | 89.52 | 87.36 | 88.40 |
| test_finetuned_known_fix | rouge1 | 1225 | 47.17 | 31.44 | 33.75 |
| test_finetuned_known_fix | rouge2 | 1225 | 20.29 | 12.98 | 13.87 |
| test_finetuned_known_fix | rougeL | 1225 | 35.18 | 23.65 | 25.10 |
| test_finetuned_retrieved_fix | bertscore | 1225 | 89.14 | 87.11 | 88.08 |
| test_finetuned_retrieved_fix | rouge1 | 1225 | 45.72 | 31.02 | 32.44 |
| test_finetuned_retrieved_fix | rouge2 | 1225 | 19.54 | 12.67 | 13.19 |
| test_finetuned_retrieved_fix | rougeL | 1225 | 34.02 | 23.40 | 24.12 |
| test_pretrained_retrieved_fix | bertscore | 1225 | 88.99 | 85.24 | 87.03 |
| test_pretrained_retrieved_fix | rouge1 | 1225 | 46.65 | 18.76 | 21.55 |
| test_pretrained_retrieved_fix | rouge2 | 1225 | 18.71 | 7.29 | 8.20 |
| test_pretrained_retrieved_fix | rougeL | 1225 | 37.28 | 14.91 | 17.06 |
| test_finetuned_gold_article_fix | bertscore | 1225 | 89.43 | 87.34 | 88.34 |
| test_finetuned_gold_article_fix | rouge1 | 1225 | 47.14 | 31.74 | 33.58 |
| test_finetuned_gold_article_fix | rouge2 | 1225 | 20.50 | 13.19 | 13.86 |
| test_finetuned_gold_article_fix | rougeL | 1225 | 34.97 | 23.90 | 24.87 |
| test_pretrained_gold_article_fix | bertscore | 1225 | 89.11 | 85.34 | 87.14 |
| test_pretrained_gold_article_fix | rouge1 | 1225 | 47.54 | 19.26 | 22.12 |
| test_pretrained_gold_article_fix | rouge2 | 1225 | 19.58 | 7.59 | 8.53 |
| test_pretrained_gold_article_fix | rougeL | 1225 | 38.01 | 15.36 | 17.53 |

### macro_across_gold_labels

| Condition | Metric | n | P | R | F1 |
|---|---|---:|---:|---:|---:|
| test_pretrained_known | bertscore | 1225 | 88.13 | 85.08 | 86.52 |
| test_pretrained_known | rouge1 | 1225 | 43.73 | 20.61 | 21.06 |
| test_pretrained_known | rouge2 | 1225 | 16.27 | 8.06 | 7.67 |
| test_pretrained_known | rougeL | 1225 | 34.48 | 16.62 | 16.57 |
| test_finetuned_known | bertscore | 1225 | 83.31 | 85.69 | 84.38 |
| test_finetuned_known | rouge1 | 1225 | 26.36 | 32.51 | 21.79 |
| test_finetuned_known | rouge2 | 1225 | 10.98 | 12.96 | 8.72 |
| test_finetuned_known | rougeL | 1225 | 21.12 | 27.68 | 17.64 |
| valsub_finetuned_baseline | bertscore | 300 | 82.35 | 85.65 | 83.80 |
| valsub_finetuned_baseline | rouge1 | 300 | 23.90 | 34.48 | 20.94 |
| valsub_finetuned_baseline | rouge2 | 300 | 10.28 | 15.68 | 9.02 |
| valsub_finetuned_baseline | rougeL | 300 | 17.41 | 28.28 | 15.51 |
| valsub_finetuned_nrng3 | bertscore | 300 | 88.03 | 86.92 | 87.43 |
| valsub_finetuned_nrng3 | rouge1 | 300 | 42.21 | 33.26 | 32.22 |
| valsub_finetuned_nrng3 | rouge2 | 300 | 18.55 | 15.58 | 14.44 |
| valsub_finetuned_nrng3 | rougeL | 300 | 29.50 | 24.08 | 22.67 |
| valsub_finetuned_nrng4 | bertscore | 300 | 87.95 | 86.93 | 87.39 |
| valsub_finetuned_nrng4 | rouge1 | 300 | 41.35 | 34.12 | 32.26 |
| valsub_finetuned_nrng4 | rouge2 | 300 | 18.30 | 15.91 | 14.50 |
| valsub_finetuned_nrng4 | rougeL | 300 | 29.14 | 24.84 | 22.87 |
| valsub_finetuned_reppen1p2 | bertscore | 300 | 83.11 | 85.82 | 84.32 |
| valsub_finetuned_reppen1p2 | rouge1 | 300 | 24.63 | 34.63 | 21.20 |
| valsub_finetuned_reppen1p2 | rouge2 | 300 | 10.23 | 15.88 | 8.93 |
| valsub_finetuned_reppen1p2 | rougeL | 300 | 17.71 | 28.16 | 15.53 |
| test_pretrained_known_fix | bertscore | 1225 | 88.60 | 85.08 | 86.75 |
| test_pretrained_known_fix | rouge1 | 1225 | 45.75 | 19.24 | 21.03 |
| test_pretrained_known_fix | rouge2 | 1225 | 17.58 | 7.21 | 7.61 |
| test_pretrained_known_fix | rougeL | 1225 | 36.26 | 15.31 | 16.52 |
| test_finetuned_known_fix | bertscore | 1225 | 88.82 | 86.88 | 87.81 |
| test_finetuned_known_fix | rouge1 | 1225 | 45.25 | 30.61 | 31.60 |
| test_finetuned_known_fix | rouge2 | 1225 | 18.63 | 12.55 | 12.64 |
| test_finetuned_known_fix | rougeL | 1225 | 33.59 | 23.19 | 23.50 |
| test_finetuned_retrieved_fix | bertscore | 1225 | 88.59 | 86.74 | 87.61 |
| test_finetuned_retrieved_fix | rouge1 | 1225 | 44.59 | 31.46 | 31.10 |
| test_finetuned_retrieved_fix | rouge2 | 1225 | 19.33 | 13.94 | 13.23 |
| test_finetuned_retrieved_fix | rougeL | 1225 | 33.50 | 24.45 | 23.51 |
| test_pretrained_retrieved_fix | bertscore | 1225 | 88.70 | 85.13 | 86.82 |
| test_pretrained_retrieved_fix | rouge1 | 1225 | 46.39 | 20.05 | 21.51 |
| test_pretrained_retrieved_fix | rouge2 | 1225 | 19.02 | 8.89 | 8.88 |
| test_pretrained_retrieved_fix | rougeL | 1225 | 37.22 | 16.23 | 17.31 |
| test_finetuned_gold_article_fix | bertscore | 1225 | 88.81 | 86.91 | 87.80 |
| test_finetuned_gold_article_fix | rouge1 | 1225 | 45.73 | 32.02 | 31.83 |
| test_finetuned_gold_article_fix | rouge2 | 1225 | 20.12 | 14.39 | 13.72 |
| test_finetuned_gold_article_fix | rougeL | 1225 | 34.14 | 24.81 | 23.92 |
| test_pretrained_gold_article_fix | bertscore | 1225 | 88.86 | 85.23 | 86.95 |
| test_pretrained_gold_article_fix | rouge1 | 1225 | 47.46 | 20.51 | 22.33 |
| test_pretrained_gold_article_fix | rouge2 | 1225 | 19.82 | 9.00 | 9.22 |
| test_pretrained_gold_article_fix | rougeL | 1225 | 37.91 | 16.65 | 17.89 |

### corpus_micro

| Condition | Metric | n | P | R | F1 |
|---|---|---:|---:|---:|---:|
| test_pretrained_known | rouge1 | 1225 | 31.93 | 11.96 | 17.40 |
| test_pretrained_known | rouge2 | 1225 | 13.21 | 4.84 | 7.09 |
| test_pretrained_known | rougeL | 1225 | 24.86 | 9.31 | 13.55 |
| test_finetuned_known | rouge1 | 1225 | 8.61 | 27.73 | 13.14 |
| test_finetuned_known | rouge2 | 1225 | 2.83 | 9.20 | 4.33 |
| test_finetuned_known | rougeL | 1225 | 7.16 | 23.07 | 10.93 |
| valsub_finetuned_baseline | rouge1 | 300 | 7.46 | 28.78 | 11.84 |
| valsub_finetuned_baseline | rouge2 | 300 | 2.44 | 9.49 | 3.88 |
| valsub_finetuned_baseline | rougeL | 300 | 6.28 | 24.22 | 9.97 |
| valsub_finetuned_nrng3 | rouge1 | 300 | 45.01 | 26.83 | 33.62 |
| valsub_finetuned_nrng3 | rouge2 | 300 | 17.01 | 10.06 | 12.64 |
| valsub_finetuned_nrng3 | rougeL | 300 | 28.88 | 17.22 | 21.57 |
| valsub_finetuned_nrng4 | rouge1 | 300 | 42.63 | 27.89 | 33.72 |
| valsub_finetuned_nrng4 | rouge2 | 300 | 15.86 | 10.30 | 12.49 |
| valsub_finetuned_nrng4 | rougeL | 300 | 27.83 | 18.21 | 22.01 |
| valsub_finetuned_reppen1p2 | rouge1 | 300 | 8.12 | 29.28 | 12.71 |
| valsub_finetuned_reppen1p2 | rouge2 | 300 | 2.68 | 9.74 | 4.20 |
| valsub_finetuned_reppen1p2 | rougeL | 300 | 6.68 | 24.10 | 10.46 |
| test_pretrained_known_fix | rouge1 | 1225 | 42.78 | 10.64 | 17.04 |
| test_pretrained_known_fix | rouge2 | 1225 | 18.18 | 4.35 | 7.02 |
| test_pretrained_known_fix | rougeL | 1225 | 33.42 | 8.32 | 13.32 |
| test_finetuned_known_fix | rouge1 | 1225 | 46.84 | 25.61 | 33.12 |
| test_finetuned_known_fix | rouge2 | 1225 | 17.70 | 9.57 | 12.43 |
| test_finetuned_known_fix | rougeL | 1225 | 30.75 | 16.81 | 21.74 |
| test_finetuned_retrieved_fix | rouge1 | 1225 | 43.53 | 24.68 | 31.50 |
| test_finetuned_retrieved_fix | rouge2 | 1225 | 15.63 | 8.78 | 11.24 |
| test_finetuned_retrieved_fix | rougeL | 1225 | 28.51 | 16.17 | 20.63 |
| test_pretrained_retrieved_fix | rouge1 | 1225 | 41.59 | 10.39 | 16.63 |
| test_pretrained_retrieved_fix | rouge2 | 1225 | 16.91 | 4.06 | 6.55 |
| test_pretrained_retrieved_fix | rougeL | 1225 | 32.18 | 8.04 | 12.87 |
| test_finetuned_gold_article_fix | rouge1 | 1225 | 46.43 | 25.76 | 33.13 |
| test_finetuned_gold_article_fix | rouge2 | 1225 | 17.73 | 9.73 | 12.57 |
| test_finetuned_gold_article_fix | rougeL | 1225 | 30.33 | 16.83 | 21.65 |
| test_pretrained_gold_article_fix | rouge1 | 1225 | 42.57 | 10.83 | 17.26 |
| test_pretrained_gold_article_fix | rouge2 | 1225 | 17.78 | 4.35 | 6.99 |
| test_pretrained_gold_article_fix | rougeL | 1225 | 32.84 | 8.35 | 13.32 |

### by_gold_label (F1 only)

| Condition | Metric | true | false | mixture | unproven |
|---|---|---:|---:|---:|---:|
| test_finetuned_gold_article_fix | bertscore | 89.27 (n=636) | 87.39 (n=382) | 87.19 (n=166) | 87.36 (n=41) |
| test_finetuned_gold_article_fix | rouge1 | 35.16 (n=636) | 31.69 (n=382) | 33.46 (n=166) | 27.02 (n=41) |
| test_finetuned_gold_article_fix | rouge2 | 13.33 (n=636) | 14.68 (n=382) | 14.28 (n=166) | 12.58 (n=41) |
| test_finetuned_gold_article_fix | rougeL | 25.87 (n=636) | 23.95 (n=382) | 23.88 (n=166) | 21.97 (n=41) |
| test_finetuned_known | bertscore | 88.21 (n=636) | 83.51 (n=382) | 82.54 (n=166) | 83.25 (n=41) |
| test_finetuned_known | rouge1 | 32.03 (n=636) | 19.88 (n=382) | 19.23 (n=166) | 16.02 (n=41) |
| test_finetuned_known | rouge2 | 12.55 (n=636) | 9.01 (n=382) | 8.31 (n=166) | 5.01 (n=41) |
| test_finetuned_known | rougeL | 24.61 (n=636) | 16.62 (n=382) | 16.35 (n=166) | 12.98 (n=41) |
| test_finetuned_known_fix | bertscore | 89.36 (n=636) | 87.42 (n=382) | 87.24 (n=166) | 87.20 (n=41) |
| test_finetuned_known_fix | rouge1 | 35.64 (n=636) | 31.42 (n=382) | 33.94 (n=166) | 25.38 (n=41) |
| test_finetuned_known_fix | rouge2 | 13.93 (n=636) | 14.21 (n=382) | 14.30 (n=166) | 8.11 (n=41) |
| test_finetuned_known_fix | rougeL | 26.48 (n=636) | 23.81 (n=382) | 24.15 (n=166) | 19.56 (n=41) |
| test_finetuned_retrieved_fix | bertscore | 89.05 (n=636) | 87.07 (n=382) | 86.85 (n=166) | 87.49 (n=41) |
| test_finetuned_retrieved_fix | rouge1 | 34.15 (n=636) | 30.33 (n=382) | 31.82 (n=166) | 28.10 (n=41) |
| test_finetuned_retrieved_fix | rouge2 | 12.83 (n=636) | 13.83 (n=382) | 13.11 (n=166) | 13.13 (n=41) |
| test_finetuned_retrieved_fix | rougeL | 25.17 (n=636) | 23.03 (n=382) | 22.88 (n=166) | 22.95 (n=41) |
| test_pretrained_gold_article_fix | bertscore | 87.66 (n=636) | 86.73 (n=382) | 86.03 (n=166) | 87.40 (n=41) |
| test_pretrained_gold_article_fix | rouge1 | 23.00 (n=636) | 21.97 (n=382) | 18.00 (n=166) | 26.34 (n=41) |
| test_pretrained_gold_article_fix | rouge2 | 7.54 (n=636) | 10.36 (n=382) | 7.36 (n=166) | 11.60 (n=41) |
| test_pretrained_gold_article_fix | rougeL | 17.90 (n=636) | 17.78 (n=382) | 14.61 (n=166) | 21.27 (n=41) |
| test_pretrained_known | bertscore | 87.58 (n=636) | 86.31 (n=382) | 85.95 (n=166) | 86.22 (n=41) |
| test_pretrained_known | rouge1 | 23.16 (n=636) | 21.57 (n=382) | 19.15 (n=166) | 20.36 (n=41) |
| test_pretrained_known | rouge2 | 7.80 (n=636) | 10.07 (n=382) | 8.19 (n=166) | 4.63 (n=41) |
| test_pretrained_known | rougeL | 18.04 (n=636) | 17.53 (n=382) | 15.73 (n=166) | 14.97 (n=41) |
| test_pretrained_known_fix | bertscore | 87.71 (n=636) | 86.66 (n=382) | 86.15 (n=166) | 86.49 (n=41) |
| test_pretrained_known_fix | rouge1 | 23.18 (n=636) | 21.50 (n=382) | 19.11 (n=166) | 20.33 (n=41) |
| test_pretrained_known_fix | rouge2 | 7.83 (n=636) | 10.30 (n=382) | 8.32 (n=166) | 3.99 (n=41) |
| test_pretrained_known_fix | rougeL | 18.06 (n=636) | 17.65 (n=382) | 15.66 (n=166) | 14.72 (n=41) |
| test_pretrained_retrieved_fix | bertscore | 87.63 (n=636) | 86.48 (n=382) | 85.96 (n=166) | 87.22 (n=41) |
| test_pretrained_retrieved_fix | rouge1 | 22.68 (n=636) | 21.03 (n=382) | 17.59 (n=166) | 24.74 (n=41) |
| test_pretrained_retrieved_fix | rouge2 | 7.34 (n=636) | 9.79 (n=382) | 7.12 (n=166) | 11.26 (n=41) |
| test_pretrained_retrieved_fix | rougeL | 17.59 (n=636) | 17.02 (n=382) | 14.32 (n=166) | 20.30 (n=41) |
| valsub_finetuned_baseline | bertscore | 87.60 (n=142) | 82.33 (n=102) | 81.97 (n=51) | 83.29 (n=5) |
| valsub_finetuned_baseline | rouge1 | 29.67 (n=142) | 17.90 (n=102) | 17.26 (n=51) | 18.92 (n=5) |
| valsub_finetuned_baseline | rouge2 | 11.60 (n=142) | 7.70 (n=102) | 6.63 (n=51) | 10.15 (n=5) |
| valsub_finetuned_baseline | rougeL | 21.90 (n=142) | 14.57 (n=102) | 13.82 (n=51) | 11.77 (n=5) |
| valsub_finetuned_nrng3 | bertscore | 89.31 (n=142) | 87.09 (n=102) | 87.15 (n=51) | 86.17 (n=5) |
| valsub_finetuned_nrng3 | rouge1 | 36.01 (n=142) | 31.91 (n=102) | 34.23 (n=51) | 26.74 (n=5) |
| valsub_finetuned_nrng3 | rouge2 | 14.32 (n=142) | 13.90 (n=102) | 12.78 (n=51) | 16.74 (n=5) |
| valsub_finetuned_nrng3 | rougeL | 25.47 (n=142) | 23.45 (n=102) | 22.17 (n=51) | 19.58 (n=5) |
| valsub_finetuned_nrng4 | bertscore | 89.26 (n=142) | 86.95 (n=102) | 87.05 (n=51) | 86.32 (n=5) |
| valsub_finetuned_nrng4 | rouge1 | 35.96 (n=142) | 31.77 (n=102) | 34.10 (n=51) | 27.21 (n=5) |
| valsub_finetuned_nrng4 | rouge2 | 14.28 (n=142) | 14.05 (n=102) | 13.27 (n=51) | 16.40 (n=5) |
| valsub_finetuned_nrng4 | rougeL | 25.70 (n=142) | 23.33 (n=102) | 23.28 (n=51) | 19.19 (n=5) |
| valsub_finetuned_reppen1p2 | bertscore | 87.78 (n=142) | 83.00 (n=102) | 82.11 (n=51) | 84.39 (n=5) |
| valsub_finetuned_reppen1p2 | rouge1 | 29.98 (n=142) | 19.52 (n=102) | 17.14 (n=51) | 18.16 (n=5) |
| valsub_finetuned_reppen1p2 | rouge2 | 11.63 (n=142) | 8.07 (n=102) | 6.48 (n=51) | 9.54 (n=5) |
| valsub_finetuned_reppen1p2 | rougeL | 21.97 (n=142) | 15.46 (n=102) | 13.70 (n=51) | 11.01 (n=5) |

## Paired comparisons (F1, percentage points, 95% article-group bootstrap CI)

| Comparison | Metric | pairs | A | B | B−A | CI low | CI high | share improved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| finetuning_effect | bertscore | 1225 | 86.92 | 85.81 | -1.11 | -1.37 | -0.85 | 49.55 |
| finetuning_effect | rouge1 | 1225 | 22.03 | 25.97 | 3.95 | 2.98 | 4.90 | 62.86 |
| finetuning_effect | rouge2 | 1225 | 8.45 | 10.62 | 2.17 | 1.46 | 2.84 | 51.59 |
| finetuning_effect | rougeL | 1225 | 17.47 | 20.61 | 3.14 | 2.29 | 3.93 | 60.98 |
| retrieved_vs_known_evidence_fix | bertscore | 1225 | 88.40 | 88.08 | -0.31 | -0.43 | -0.20 | 39.67 |
| retrieved_vs_known_evidence_fix | rouge1 | 1225 | 33.75 | 32.44 | -1.31 | -1.99 | -0.70 | 37.31 |
| retrieved_vs_known_evidence_fix | rouge2 | 1225 | 13.87 | 13.19 | -0.68 | -1.25 | -0.10 | 33.88 |
| retrieved_vs_known_evidence_fix | rougeL | 1225 | 25.10 | 24.12 | -0.98 | -1.59 | -0.42 | 36.98 |
| finetuning_effect_retrieved_fix | bertscore | 1225 | 87.03 | 88.08 | 1.05 | 0.93 | 1.18 | 67.43 |
| finetuning_effect_retrieved_fix | rouge1 | 1225 | 21.55 | 32.44 | 10.89 | 10.15 | 11.70 | 75.43 |
| finetuning_effect_retrieved_fix | rouge2 | 1225 | 8.20 | 13.19 | 4.99 | 4.45 | 5.56 | 62.61 |
| finetuning_effect_retrieved_fix | rougeL | 1225 | 17.06 | 24.12 | 7.05 | 6.40 | 7.73 | 70.45 |
| pretrained_retrieved_vs_known_evidence_fix | bertscore | 1225 | 87.13 | 87.03 | -0.10 | -0.24 | 0.01 | 40.98 |
| pretrained_retrieved_vs_known_evidence_fix | rouge1 | 1225 | 22.01 | 21.55 | -0.46 | -1.09 | 0.14 | 38.53 |
| pretrained_retrieved_vs_known_evidence_fix | rouge2 | 1225 | 8.54 | 8.20 | -0.33 | -0.85 | 0.23 | 29.47 |
| pretrained_retrieved_vs_known_evidence_fix | rougeL | 1225 | 17.50 | 17.06 | -0.43 | -1.00 | 0.13 | 36.98 |
| gold_article_vs_known_evidence_fix | bertscore | 1225 | 88.40 | 88.34 | -0.06 | -0.14 | 0.03 | 43.18 |
| gold_article_vs_known_evidence_fix | rouge1 | 1225 | 33.75 | 33.58 | -0.18 | -0.76 | 0.40 | 38.78 |
| gold_article_vs_known_evidence_fix | rouge2 | 1225 | 13.87 | 13.86 | -0.02 | -0.55 | 0.54 | 36.24 |
| gold_article_vs_known_evidence_fix | rougeL | 1225 | 25.10 | 24.87 | -0.23 | -0.74 | 0.31 | 39.02 |
| finetuning_effect_gold_article_fix | bertscore | 1225 | 87.14 | 88.34 | 1.20 | 1.08 | 1.33 | 69.80 |
| finetuning_effect_gold_article_fix | rouge1 | 1225 | 22.12 | 33.58 | 11.46 | 10.69 | 12.32 | 76.08 |
| finetuning_effect_gold_article_fix | rouge2 | 1225 | 8.53 | 13.86 | 5.32 | 4.77 | 5.92 | 63.67 |
| finetuning_effect_gold_article_fix | rougeL | 1225 | 17.53 | 24.87 | 7.35 | 6.69 | 8.04 | 71.67 |
| pretrained_gold_article_vs_known_evidence_fix | bertscore | 1225 | 87.13 | 87.14 | 0.01 | -0.11 | 0.12 | 42.12 |
| pretrained_gold_article_vs_known_evidence_fix | rouge1 | 1225 | 22.01 | 22.12 | 0.10 | -0.50 | 0.69 | 37.80 |
| pretrained_gold_article_vs_known_evidence_fix | rouge2 | 1225 | 8.54 | 8.53 | -0.00 | -0.51 | 0.57 | 29.31 |
| pretrained_gold_article_vs_known_evidence_fix | rougeL | 1225 | 17.50 | 17.53 | 0.03 | -0.52 | 0.59 | 36.65 |
| retrieved_vs_gold_article_fix | bertscore | 1225 | 88.34 | 88.08 | -0.26 | -0.33 | -0.18 | 17.22 |
| retrieved_vs_gold_article_fix | rouge1 | 1225 | 33.58 | 32.44 | -1.14 | -1.54 | -0.75 | 9.80 |
| retrieved_vs_gold_article_fix | rouge2 | 1225 | 13.86 | 13.19 | -0.66 | -0.96 | -0.37 | 10.20 |
| retrieved_vs_gold_article_fix | rougeL | 1225 | 24.87 | 24.12 | -0.76 | -1.10 | -0.42 | 10.37 |
| valsub_nrng3_vs_baseline | bertscore | 300 | 84.78 | 88.14 | 3.36 | 2.93 | 3.82 | 60.33 |
| valsub_nrng3_vs_baseline | rouge1 | 300 | 23.38 | 34.16 | 10.78 | 9.16 | 12.42 | 51.00 |
| valsub_nrng3_vs_baseline | rouge2 | 300 | 9.41 | 13.96 | 4.55 | 3.61 | 5.59 | 46.67 |
| valsub_nrng3_vs_baseline | rougeL | 300 | 17.87 | 24.12 | 6.26 | 5.06 | 7.53 | 47.67 |
| valsub_nrng4_vs_baseline | bertscore | 300 | 84.78 | 88.05 | 3.27 | 2.84 | 3.72 | 59.33 |
| valsub_nrng4_vs_baseline | rouge1 | 300 | 23.38 | 34.07 | 10.70 | 9.08 | 12.28 | 48.33 |
| valsub_nrng4_vs_baseline | rouge2 | 300 | 9.41 | 14.07 | 4.66 | 3.68 | 5.67 | 46.00 |
| valsub_nrng4_vs_baseline | rougeL | 300 | 17.87 | 24.37 | 6.51 | 5.34 | 7.74 | 46.67 |
| valsub_reppen1p2_vs_baseline | bertscore | 300 | 84.78 | 85.14 | 0.36 | 0.09 | 0.62 | 33.33 |
| valsub_reppen1p2_vs_baseline | rouge1 | 300 | 23.38 | 24.04 | 0.66 | -0.21 | 1.49 | 29.33 |
| valsub_reppen1p2_vs_baseline | rouge2 | 300 | 9.41 | 9.51 | 0.10 | -0.43 | 0.58 | 27.00 |
| valsub_reppen1p2_vs_baseline | rougeL | 300 | 17.87 | 18.16 | 0.30 | -0.40 | 0.95 | 28.67 |
| finetuning_effect_with_fix | bertscore | 1225 | 87.13 | 88.40 | 1.26 | 1.13 | 1.40 | 70.29 |
| finetuning_effect_with_fix | rouge1 | 1225 | 22.01 | 33.75 | 11.74 | 10.94 | 12.58 | 77.47 |
| finetuning_effect_with_fix | rouge2 | 1225 | 8.54 | 13.87 | 5.33 | 4.74 | 5.93 | 63.92 |
| finetuning_effect_with_fix | rougeL | 1225 | 17.50 | 25.10 | 7.60 | 6.94 | 8.30 | 73.06 |
| decoding_fix_effect_finetuned | bertscore | 1225 | 85.81 | 88.40 | 2.58 | 2.37 | 2.81 | 51.43 |
| decoding_fix_effect_finetuned | rouge1 | 1225 | 25.97 | 33.75 | 7.78 | 7.01 | 8.60 | 40.65 |
| decoding_fix_effect_finetuned | rouge2 | 1225 | 10.62 | 13.87 | 3.25 | 2.79 | 3.73 | 37.39 |
| decoding_fix_effect_finetuned | rougeL | 1225 | 20.61 | 25.10 | 4.49 | 3.92 | 5.08 | 38.45 |
| decoding_fix_effect_pretrained | bertscore | 1225 | 86.92 | 87.13 | 0.22 | 0.15 | 0.29 | 28.49 |
| decoding_fix_effect_pretrained | rouge1 | 1225 | 22.03 | 22.01 | -0.02 | -0.30 | 0.26 | 10.20 |
| decoding_fix_effect_pretrained | rouge2 | 1225 | 8.45 | 8.54 | 0.08 | -0.15 | 0.31 | 10.04 |
| decoding_fix_effect_pretrained | rougeL | 1225 | 17.47 | 17.50 | 0.03 | -0.22 | 0.27 | 10.61 |

## Scorer

- test_pretrained_known: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 10, 'blank_predictions_scored_zero': 0}
- test_finetuned_known: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 400, 'blank_predictions_scored_zero': 0}
- valsub_finetuned_baseline: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 3, 'predictions_over_capacity': 123, 'blank_predictions_scored_zero': 0}
- valsub_finetuned_nrng3: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 3, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- valsub_finetuned_nrng4: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 3, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- valsub_finetuned_reppen1p2: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 3, 'predictions_over_capacity': 112, 'blank_predictions_scored_zero': 0}
- test_pretrained_known_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- test_finetuned_known_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- test_finetuned_retrieved_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- test_pretrained_retrieved_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- test_finetuned_gold_article_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}
- test_pretrained_gold_article_fix: {'hash': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)_fast-tokenizer', 'settings': {'model_type': 'roberta-large', 'num_layers': 17, 'idf': False, 'rescale_with_baseline': False, 'use_fast_tokenizer': True, 'return_hash': True, 'batch_size': 32}, 'bert_score_module_version': '0.3.12', 'bert_score_installed_version': '0.3.13', 'token_capacity': 512, 'references_over_capacity': 16, 'predictions_over_capacity': 0, 'blank_predictions_scored_zero': 0}

## Copy / support diagnostics

- test_pretrained_known: {'mean_4gram_copy_rate_from_evidence': 0.48745471941573854, 'share_outputs_mostly_copied(>=0.8)': 0.35020408163265304, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.8850559092484988, 'bertscore_f1_other': 0.8672754572406751, 'rougeL_f1_verbatim_subset': 0.2886160873101224, 'rougeL_f1_other': 0.16115043969611959, 'blank': 0, 'length_capped': 5, 'median_generated_tokens': 23.0}
- test_finetuned_known: {'mean_4gram_copy_rate_from_evidence': 0.2218023989713452, 'share_outputs_mostly_copied(>=0.8)': 0.12408163265306123, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.8677233728078696, 'bertscore_f1_other': 0.8569680300477432, 'rougeL_f1_verbatim_subset': 0.26930118448925766, 'rougeL_f1_other': 0.1985810468043738, 'blank': 0, 'length_capped': 345, 'median_generated_tokens': 44.0}
- test_pretrained_known_fix: {'mean_4gram_copy_rate_from_evidence': 0.5060135601746238, 'share_outputs_mostly_copied(>=0.8)': 0.3795918367346939, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.888722307406939, 'bertscore_f1_other': 0.8692502187267286, 'rougeL_f1_verbatim_subset': 0.27215513866973523, 'rougeL_f1_other': 0.1634102708443666, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 22.0}
- test_finetuned_known_fix: {'mean_4gram_copy_rate_from_evidence': 0.3289019702481554, 'share_outputs_mostly_copied(>=0.8)': 0.17877551020408164, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.9015982508659363, 'bertscore_f1_other': 0.8818610643142979, 'rougeL_f1_verbatim_subset': 0.36079137232535025, 'rougeL_f1_other': 0.23794383860561602, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 38.0}
- test_finetuned_retrieved_fix: {'mean_4gram_copy_rate_from_evidence': 0.32550896268419516, 'share_outputs_mostly_copied(>=0.8)': 0.17469387755102042, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.8995134890079498, 'bertscore_f1_other': 0.8786044482226786, 'rougeL_f1_verbatim_subset': 0.35235436327684333, 'rougeL_f1_other': 0.22796042755589366, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 39.0}
- test_pretrained_retrieved_fix: {'mean_4gram_copy_rate_from_evidence': 0.5019412067244454, 'share_outputs_mostly_copied(>=0.8)': 0.38448979591836735, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.8913016952001132, 'bertscore_f1_other': 0.8677893199877108, 'rougeL_f1_verbatim_subset': 0.27074686449319324, 'rougeL_f1_other': 0.15873283306124478, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 22.0}
- test_finetuned_gold_article_fix: {'mean_4gram_copy_rate_from_evidence': 0.33886314250575855, 'share_outputs_mostly_copied(>=0.8)': 0.1836734693877551, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.9006757506957421, 'bertscore_f1_other': 0.8813379500554577, 'rougeL_f1_verbatim_subset': 0.3569411070174872, 'rougeL_f1_other': 0.23588146175164737, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 38.0}
- test_pretrained_gold_article_fix: {'mean_4gram_copy_rate_from_evidence': 0.521316931238017, 'share_outputs_mostly_copied(>=0.8)': 0.39510204081632655, 'verbatim_reference_subset_n': 130, 'bertscore_f1_verbatim_subset': 0.8918415752741007, 'bertscore_f1_other': 0.8689602570990994, 'rougeL_f1_verbatim_subset': 0.27241937247245857, 'rougeL_f1_other': 0.16373861948694055, 'blank': 0, 'length_capped': 0, 'median_generated_tokens': 23.0}

## Retrieval condition

{'retrieved': {'status': 'run', 'path': 'C:\\Users\\uzair\\NLP\\team_repo\\retrieval\\evidence\\retrieved_test.jsonl', 'conditions': {'test_finetuned_retrieved_fix': {'no_repeat_ngram_size': 3}, 'test_pretrained_retrieved_fix': {'no_repeat_ngram_size': 3}}, 'inputs_over_512': 0, 'upstream_rows': 1225, 'eligible': 1225, 'covered': 1225, 'coverage': 1.0, 'missing_ids': [], 'modes': {'pipeline_final_sentences': 1225}}, 'gold_article': {'status': 'run', 'path': 'C:\\Users\\uzair\\NLP\\team_repo\\retrieval\\evidence\\gold_article_test.jsonl', 'conditions': {'test_finetuned_gold_article_fix': {'no_repeat_ngram_size': 3}, 'test_pretrained_gold_article_fix': {'no_repeat_ngram_size': 3}}, 'inputs_over_512': 0, 'upstream_rows': 1225, 'eligible': 1225, 'covered': 1225, 'coverage': 1.0, 'missing_ids': [], 'modes': {'pipeline_final_sentences': 1225}}, 'retrieved_article_matches_gold': {'claims': 1225, 'same_article': 880}}
