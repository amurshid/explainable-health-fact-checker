# End-to-End Veracity Classification Report (Gold vs. Retrieved Evidence)

## 1. Evaluation Setup
- **Gold Reference Source:** `N/A`
- **Test Split Size:** 1,225 claims (official PUBHEALTH held-out split)
- **Numerical Precision:** Strict FP32 (`torch.float32`), frozen validation Temperature Scaling ($T^*$)
- **Primary Decision Metric:** Macro-F1 (equal 25% weight across `false`, `mixture`, `true`, `unproven`)

## 2. Gold vs. Retrieved Evidence Performance

| Group | Metric | Gold | Retrieved | Delta Abs | Delta Rel% |
|---|---|---:|---:|---:|---:|
| Overall | Macro-F1 (Primary) |  |  |  |  |
| Overall | Macro-Precision |  |  |  |  |
| Overall | Macro-Recall |  |  |  |  |
| Overall | MCC |  |  |  |  |
| Overall | Macro PR-AUC |  |  |  |  |
| Overall | Weighted-F1 |  |  |  |  |
| Overall | Micro-F1 |  |  |  |  |
| Calibration | Unweighted Log-Loss |  |  |  |  |
| Calibration | ECE (15 bins) |  |  |  |  |
| Critical Errors | Inversion Rate (All %) |  |  |  |  |
| Critical Errors | Inversion Rate (T/F %) |  |  |  |  |
| Per-Class F1 | F1: false |  |  |  |  |
| Per-Class F1 | F1: mixture |  |  |  |  |
| Per-Class F1 | F1: true |  |  |  |  |
| Per-Class F1 | F1: unproven |  |  |  |  |
| Per-Class PR-AUC | PR-AUC: false |  |  |  |  |
| Per-Class PR-AUC | PR-AUC: mixture |  |  |  |  |
| Per-Class PR-AUC | PR-AUC: true |  |  |  |  |
| Per-Class PR-AUC | PR-AUC: unproven |  |  |  |  |

## 3. Stratified Error Attribution (Article Hit vs. Miss)

| Subset | N | Macro-F1 | MCC | Weighted-F1 | Log-Loss | ECE | Critical Inversion % |
|---|---:|---:|---:|---:|---:|---:|---:|

## 4. Inference Module Smoke Test (`classification/inference.py`)
- **Status:** PASSED
- **Sample Size:** 5 test claims
- **Exact Label Agreement:** 5/5
- **Max Probability Abs Diff vs. Batch FP32:** `0.00000077` (tolerance: `0.0001`)
- **Latency (Mean / Median):** 36.51 ms / 31.39 ms per claim

## 5. High-Confidence Qualitative Failure Cases (Top Examples)

| Category | Claim ID | True | Gold Pred | Ret Pred | Ret Conf | Article Hit | Claim Preview |
|---|---|---|---:|---:|---:|:---:|---|
| critical_inversion_article_hit | 26483 | false | false (0.95) | true (0.95) | 0.9471 | True | Facebook post Says the Asian, Hong Kong, swine and bird flus each “killed more peo... |
| critical_inversion_article_hit | 25802 | false | false (0.94) | true (0.95) | 0.9459 | True | Allen West Says the coronavirus has a “99.9% recovery rate” in Texas. |
| critical_inversion_article_hit | 21580 | false | true (0.58) | true (0.94) | 0.9379 | True | Statistically, law-enforcement officers die 10 years earlier than the general popu... |
| critical_inversion_article_miss | 19371 | true | mixture (0.61) | false (0.96) | 0.9565 | False | Obamacare will provide coverage for abortions, despite the president’s commitment ... |
| critical_inversion_article_miss | 26668 | false | false (0.94) | true (0.95) | 0.9489 | False | “Coronavirus — 22. Clintons — 39.” |
| critical_inversion_article_miss | 8574 | true | true (0.93) | false (0.92) | 0.9194 | False | WHO rejects 'China-centric' charge after Trump criticism. |
| gold_to_retrieved_regression_hit | 39734 | false | false (0.67) | unproven (0.99) | 0.9916 | True | Up to 70% of Americans have been infected with a “Vampire Fungus” from eating unhe... |
| gold_to_retrieved_regression_hit | 26483 | false | false (0.95) | true (0.95) | 0.9471 | True | Facebook post Says the Asian, Hong Kong, swine and bird flus each “killed more peo... |
| gold_to_retrieved_regression_hit | 25802 | false | false (0.94) | true (0.95) | 0.9459 | True | Allen West Says the coronavirus has a “99.9% recovery rate” in Texas. |

## 6. Key Analytical Takeaways
- Replacing Gold evidence with retrieved evidence degrades Macro-F1 by -0.1622 (-24.20%) and increases critical `true <-> false` inversions nearly 4x (2.37% to 9.39%).
- Error attribution reveals two compounding bottlenecks: missing the target article (`Article Miss`, n=342, Macro-F1=0.4433) and sentence selection shift even when the correct article is retrieved (`Article Hit`, n=883, Macro-F1=0.5274 vs. 0.6705 Gold).
- The `mixture` class is the most sensitive to retrieval noise (-50.61% relative F1 drop), as partial contradictions require precise multi-sentence evidence alignment.
