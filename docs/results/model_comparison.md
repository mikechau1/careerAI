# Model comparison (M2-07, preliminary)

Offline evaluation on the 18 fixed profiles in `eval/profiles.json` (10 real tech resumes + 8 personas, all 9 role families). Labels come from the heuristic judge in `skillpath/eval/judge.py`: role relation (title-based family) + skill fit on employer-listed skills. Recall is pooled across all models' top 50. No role filter is passed to the models.

Reproduce:

```bash
python -m skillpath.eval.harness --models tfidf semantic hybrid-text hybrid-norole hybrid
```

## Results

| Model | P@5 | P@10 | R@10 | F1@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 1. TF-IDF + cosine | 0.889 | 0.900 | 0.068 | 0.127 | 0.749 | 0.737 |
| 2. Embeddings + ChromaDB | 0.967 | 0.972 | 0.074 | 0.138 | 0.810 | 0.793 |
| 3a. Hybrid, text signals only (TF-IDF 0.5 + semantic 1.0) | 0.944 | 0.950 | 0.072 | 0.134 | 0.817 | **0.820** |
| 3b. Hybrid without the role feature | 0.956 | 0.956 | 0.073 | 0.135 | 0.905 | 0.877 |
| 3c. Hybrid, all features (app default) | 1.000 | 1.000 | 0.076 | 0.142 | 0.990 | 0.991 |

NDCG@10 by target role:

| Role | TF-IDF | Semantic | Hybrid text | Hybrid no-role | Hybrid |
|---|---:|---:|---:|---:|---:|
| AI/ML Engineer | 0.959 | 0.981 | 0.981 | 0.953 | 1.000 |
| Cloud/DevOps Engineer | 0.686 | 0.780 | 0.935 | 0.773 | 1.000 |
| Data Analyst | 0.623 | 0.692 | 0.688 | 0.836 | 1.000 |
| Data Engineer | 0.656 | 0.785 | 0.702 | 0.804 | 1.000 |
| Data Scientist | 0.726 | 0.708 | 0.811 | 0.621 | 0.951 |
| IT/Systems | 0.540 | 0.590 | 0.477 | 0.905 | 0.948 |
| QA/Test Engineer | 0.576 | 0.623 | 0.792 | 0.901 | 1.000 |
| Security Engineer | 0.750 | 0.903 | 0.899 | 0.947 | 1.000 |
| Software Engineer | 0.985 | 0.954 | 1.000 | 0.978 | 1.000 |

## How to read these numbers

1. **Semantic beats TF-IDF:** NDCG@10 0.793 vs 0.737, and P@10 0.972 vs 0.900. Neither model shares a signal with the judge, so this comparison is clean.
2. **The text-only hybrid (3a) is the fair test of "hybrid > single model".** It shares no feature with the judge and improves NDCG@10 over semantic alone (0.820 vs 0.793), with slightly lower P@10. The gain is uneven by role: large for Cloud/DevOps and QA, negative for Data Engineer and IT/Systems.
3. **3b and 3c are inflated by construction.** Model 3's skill-overlap feature is close to the judge's skill-fit signal, and its role feature *is* the judge's role signal. Their scores show the features work as designed. They are **not** evidence of better recommendations. Don't present 3c's 0.99 as a headline result.
4. **Recall is low for every model** (≈0.07 at K = 10) because the pool holds about 100–140 relevant jobs per profile. It's only comparable *between* models.

## M4-01 update: independent labels and significance

**Labels.** 72 pooled jobs (4 per profile) were relabeled in `eval/qrels_manual.csv`, picking jobs where the models disagree and jobs near the judge's relevance threshold. **These are LLM-drafted labels that a person has not reviewed yet** (draft and reasons in `eval/label_draft_llm.csv`). The LLM did not see the heuristic grades. It agreed with the heuristic on only 32 of 72 grades and flipped relevant/not relevant on 18; it rated 71% of the sample relevant against the heuristic's 88%. Rebuild or extend the worksheet with `python -m skillpath.eval.label_candidates`.

NDCG@10, heuristic labels only vs. with the 72 relabeled jobs:

| Model | Heuristic only | With 72 relabeled |
|---|---:|---:|
| 1. TF-IDF | 0.735 | 0.727 |
| 2. Embeddings + ChromaDB | 0.793 | 0.799 |
| 3a. Hybrid, text only | 0.821 | 0.819 |
| 3b. Hybrid without role | 0.877 | 0.862 |
| 3c. Hybrid, all features | 0.991 | 0.976 |

The ranking of the models does not change. 3c drops only slightly and is still near 0.98, so 72 labels are too few to correct its inflation. That needs many more independent labels, or labels from outside the judge's two signals.

**Significance.** Paired per-profile differences in NDCG@10 over the 18 profiles, with a 95% bootstrap confidence interval (5,000 resamples):

| Comparison | Heuristic only | With 72 relabeled | Profiles better / worse |
|---|---|---|---|
| Semantic − TF-IDF | +0.058 [−0.011, +0.129] | +0.072 [−0.012, +0.159] | 10 / 7 |
| Hybrid 3a − Semantic | +0.027 [−0.023, +0.079] | +0.020 [−0.047, +0.084] | 8 / 7 |
| Hybrid 3a − TF-IDF | +0.085 [+0.018, +0.164] | +0.092 [+0.015, +0.182] | 10 / 2 |

- Only **hybrid 3a over TF-IDF** is clearly better: its interval excludes zero under both label sets.
- **Semantic over TF-IDF and hybrid over semantic point the right way but are not significant**, because the intervals include zero. Read points 1 and 2 above as a trend, not a proven gain.

**Re-tuning.** `python -m skillpath.recsys.hybrid --tune` grades every job with the heuristic judge and never reads `qrels_manual.csv`, so 72 labels cannot change the weights. `eval/hybrid_weights.json` is unchanged. Tuning on human labels would need a different objective, such as optimizing only over the labeled pool.

## Before the final report

- **Review the 72 LLM-drafted labels** (`eval/label_candidates.md` and `.csv`, column `human_grade`), then run `apply --confirm-llm` again so the changes are recorded. Add more batches with `build --per-profile 10`.
- **Report the label source honestly.** Until reviewed, call these LLM-judged labels, not human labels.
- **Expect instability.** 18 profiles is a small set, so per-role numbers rest on 1–2 profiles each.
