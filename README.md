# Phishing Detection Cascade

Detects phishing websites from 87 features, and only looks at the expensive features when the cheap ones aren't enough to decide. This was Assignment 2 for CMPT 479 (AI in Security) at SFU in summer 2026.

![How many test pages each stage of the cascade decided](docs/img/cascade_stage_usage.png)

## Results

Tested on 2,286 held-out pages (half phishing, half legitimate) from the Web Page Phishing Detection dataset by Hannousse and Yahiouche.

| Model | Accuracy | Phishing recall | False positive rate |
|---|---|---|---|
| Decision tree | 93.39% | 93.96% | 7.17% |
| Linear SVM | 93.70% | 93.44% | 6.04% |
| Random forest (reproduced from the paper) | 96.19% | 96.68% | 4.29% |
| Stacked ensemble | 96.54% | 97.11% | 4.02% |
| Confidence-gated cascade | 96.02% | 96.06% | 4.02% |

- The cascade decided 90.9% of the test pages without the external features (things like domain age and page rank), which are the slowest to get for a live site. It made 4 more mistakes than the random forest out of 2,286.
- My random forest got 96.19% accuracy, and the original paper reports 96.61%. The paper used Weka with 10-fold cross-validation and I used scikit-learn with one fixed split, so it's a close reproduction and not an exact copy.
- External features were the strongest group on their own, and using all 87 features was best for every model.

## What I did

This was a solo project. I reproduced the paper's random forest as a baseline, added the other models to compare against it, and built the cascade. The cascade was my idea, and AI helped me expand it. The report is in `report/`.

## How it works

The dataset has 11,430 pages, each with 56 URL features, 24 page content features and 7 external features. Every page already has all of its features extracted, so the cascade measures which features it *would* have needed on a live site.

1. **Stage 1:** logistic regression on the URL features alone. You don't even need to load the page for these.
2. **Stage 2:** gradient boosting on URL and content features, for the pages Stage 1 wasn't sure about.
3. **Stage 3:** random forest on all 87 features, for whatever is left.

A stage passes a page on when its confidence, max(p, 1 − p), is below that stage's threshold. I picked the thresholds on a validation split of the training data only, trying 0.70 to 0.95 for both stages. The search kept the pair that sent the fewest pages to Stage 3 while phishing recall and macro F1 stayed within one percentage point of the full model. It picked 0.95 for Stage 1 and 0.80 for Stage 2. On the test set Stage 1 decided 792 pages, Stage 2 decided 1,285 and Stage 3 got the last 209.

![Confusion matrix for the cascade on the test set](docs/img/cascade_confusion_matrix.png)

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

First download `dataset_B_05_2020.csv` (3.7 MB) from [Mendeley Data](https://data.mendeley.com/datasets/c2gw7fy2j4/3) into `data/raw/` (see [data/README.md](data/README.md)). The full run took about 80 seconds on my PC and writes its tables, saved models and charts to `results/`. The split uses a fixed seed (42), so you should get the same numbers as above.

## What broke and what I'd do next

- Against the random forest, the cascade had three fewer false alarms but missed seven more phishing pages. A missed phishing page usually costs more than a false alarm, so next I'd let the threshold be stricter for pages that look legitimate than for pages that look like phishing.
- The savings are simulated. The cascade shows which features it skipped, not how many seconds that would save on a real site.
- `predict_time_seconds` in `results/metrics.csv` makes the cascade look much slower than the random forest (about 16 s against 0.08 s). That timer also covers the routing log, which runs the models one page at a time, so it isn't a fair speed comparison.
- It's one fixed train/test split on data from 2020, so it doesn't say much about phishing sites made since then.

---

Python · scikit-learn · pandas · matplotlib · CMPT 479, Summer 2026 · Data: [Hannousse and Yahiouche, Web Page Phishing Detection (Mendeley Data, v3)](https://data.mendeley.com/datasets/c2gw7fy2j4/3)

How AI was used: ChatGPT and GitHub Copilot helped me understand the paper and helped with the code and the report writing. The report ends with an AI acknowledgment that lists example prompts.

MIT License, see [LICENSE](LICENSE).
