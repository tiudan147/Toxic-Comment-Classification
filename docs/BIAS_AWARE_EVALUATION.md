# Bias-aware evaluation and improvement plan

This addition introduces a **post-training diagnostic** for the current Vietnamese toxic-comment classifier. It is inspired by the comparative/per-language evaluation practices in [toxicity-xlingual-detoxify](https://github.com/fightforbelief/toxicity-xlingual-detoxify) and the multilingual, multi-task direction in [multilingual_toxicity_classification](https://github.com/PranavShashidhara/multilingual_toxicity_classification). The real-time moderation example is [here](https://github.com/GokulG-04/Real-Time-Multilingual-AI-Content-Moderation-System).

The current project is a Vietnamese binary classifier (TF-IDF/Word2Vec with Naive Bayes and Linear SVM), so this change does not claim multilingual support or add a new model that has not been trained and validated. Instead, it adds group-level error analysis that can run against the project's existing prediction CSVs.

## Run a group audit

Prepare a CSV with gold labels and predictions encoded as `0` (non-toxic) / `1` (toxic), plus one or more **already annotated** group columns. Example schema:

```csv
label,prediction,dialect
1,1,group_a
0,1,group_b
```

Run:

```bash
python audit_bias.py \
  --input results/test_predictions.csv \
  --label-col label \
  --prediction-col pred_svm_tfidf \
  --group-cols dialect \
  --min-group-size 30 \
  --output results/bias_audit.json
```

For each group, the report includes sample count, toxic precision/recall, false-positive rate, predicted-toxic rate, toxic F1, and confusion-matrix counts. It reports max-minus-min descriptive gaps for groups meeting the configured minimum sample size. If there are multiple annotated factors, pass them all to `--group-cols`.

Run the unit tests with:

```bash
python -m unittest discover -s tests
```

## Important interpretation and privacy notes

- Do not infer identity or demographic attributes from a comment to populate group columns. Use only ethically collected, appropriately consented annotations, or non-sensitive operational groups such as language/domain where appropriate.
- Small groups and groups with no positive or negative examples have undefined or unstable rates; the report marks group eligibility and leaves undefined metrics out of gap calculations.
- Differences can reflect label quality, prevalence, domain shift, or sample size. A gap is a prompt for investigation, not proof of discrimination or a sufficient basis for blocking users.
- Keep raw comments and sensitive group data private; do not commit them to the repository. Review false positives/negatives in context and use human review for uncertain moderation decisions.

## Suggested staged roadmap

1. **Reproducible baseline:** retain current Vietnamese models, record package versions/random seeds, save validation-selected settings, and evaluate once on a held-out test set.
2. **Robust evaluation:** report precision/recall/F1, ROC-AUC when probability/decision scores are available, confusion matrices, and results on the existing out-of-domain Facebook test set. Add subgroup diagnostics only when appropriate annotations exist.
3. **Hard-example review:** sample false positives, false negatives, and low-confidence cases; correct annotation/preprocessing issues before considering weighted or focal-loss training.
4. **Multilingual extension (separate experiment):** add labeled language-specific datasets and a pretrained multilingual encoder such as XLM-R; report per-language metrics and translated-vs-original training separately. Do not mix unsupported languages into the current model or claim performance without held-out evaluations.
5. **Serving layer (optional):** expose the validated predictor behind a small API, with input validation, rate limiting, model-version metadata, and a human-review path. Avoid brittle keyword-only blocking rules; terms can be benign in context.

## Research references

- [Cross-lingual Detoxify experiments](https://github.com/fightforbelief/toxicity-xlingual-detoxify)
- [Multilingual toxicity and intent classification](https://github.com/PranavShashidhara/multilingual_toxicity_classification)
- [Real-time moderation system example](https://github.com/GokulG-04/Real-Time-Multilingual-AI-Content-Moderation-System)

A repository matching the exact title “Bias-Aware Multilingual Hate Speech Detector” could not be reliably identified from the search results, so no implementation details from that title are attributed here. The diagnostic in this repository is a small, transparent addition and should be validated against the project's datasets before use.
