# **Card fraud detection**
## **Classifying card transactions as fraud or not fraud, and choosing which ones to block automatically**

![Precision-recall curve on November: gradient boosting stays above logistic regression and above the two points of the business rule](img/pr_curve_november.png)

# **1. Business problem**
The fraud prevention team of a financial institution reviews suspicious card transactions mostly by hand, and that no longer keeps up with the volume. The institution wants a model that identifies the transactions likely to be fraud.

The data is one year of labeled history, 523,525 transactions from 26,214 clients in 2025, of which 20,485 are fraud (3.9%), and 44,451 unlabeled transactions from January 2026.

Deliverables:
- A model trained on 2025 that classifies each January 2026 transaction as fraud or not fraud.
- The January file with a fraud probability and a decision for each transaction.
- The findings and results, explained for the business.

# **2. Business assumptions**
- **The model blocks what it flags, with no human review first.** Manual review is what stopped scaling, so a human check before every block would not scale either. Consequence: a false alert is a blocked legitimate customer, not analyst time.
- **A missed fraud costs its amount, and a wrongly blocked customer costs R$10.** The R$10 (the declined purchase, a support call, some risk of losing the customer) is not in the data. It sets the threshold: the cheapest one moves from 0.07 at R$1 to 0.70 at R$50.
- **The 2025 labels are complete.** They are the only ground truth available.
- **January is not assumed to repeat December.** A new fraud pattern appeared in December (insight 03). The model has no month input, so it does not carry that pattern into January.
- **The data is almost certainly synthetic.** One transaction per minute all year (only 0.4% of the minutes of 2025 have none), hours with exactly zero fraud and categories split evenly. Real fraud is noisier, so these results are a best case.

# **3. Solution strategy**
- Step 01. Data description: two tables with the same 14 columns, no missing values and no duplicates. Four columns are groupings of other columns, and the postal code is random noise.

- Step 02. Feature engineering: the hour, calendar features and nine client history features built only from each client's earlier transactions. The fraud history is lagged one month, so a 2025 row sees only what a January row will see.

- Step 03. Exploratory data analysis: univariate, bivariate and multivariate analysis and 17 business hypotheses, each with a verdict. Every apparent effect was checked inside groups of another feature before being accepted.

- Step 04. Data preparation: 6 features kept out of 28 (hour, merchant, city, amount, new device, device type), one-hot encoded into 23 columns. Split in time: train on January to October, validate on November, December held out as the test.

- Step 05. Feature selection: permutation importance and an ablation over five validation months. Adding the client features back makes the model worse, so the 6 features stay.

- Step 06. Machine learning modelling: a business rule built from the findings as the baseline, logistic regression and gradient boosting, compared with cross-validation in time.

- Step 07. Threshold and business impact: the threshold that minimizes the cost of missed frauds plus wrongly blocked customers, measured on November and checked on December.

- Step 08. Submission: the model retrained on all of 2025 and applied to January 2026.

# **4. Top 3 data insights**
**Insight 01:** Every fraud of 2025 falls in one of four patterns of hour, merchant and city.
The four patterns cover 11% of the transactions. The other 464,363 transactions (89%) have zero frauds.

| Pattern | When and where | Fraud rate | Share of all frauds |
|---|---|---|---|
| A | 22-23h, any merchant, any city | 29.7% | 63% |
| B | 12-14h, restaurants, except in Recife and Salvador | 48.0% | 22% |
| C | 0-8h, gas station, only in Rio de Janeiro and São Paulo | 47.9% | 13% |
| D | December, 20-21h, online shops | 57.3% | 2% |

![Fraud rate in each of the four patterns and outside them, against the 3.9% base rate](img/fraud_rate_by_segment.png)

**Insight 02:** Inside the patterns, the device and the amount set the risk, and the usual rules of thumb fail.
A new device has a 12.9% fraud rate against 2.1% on a known one, and 2 to 3 times the risk inside every pattern. The amount is an inverted U: the fraud rate peaks at 6.4% between R$20 and R$40 and is 0.28% above R$100. The institution's internal score has a 3.8% to 4.0% fraud rate in every decile, so it does not rank risk. Past fraud does not predict new fraud either (4.0% against 3.9%).

![Fraud rate inside each pattern by new device, device type and amount band](img/risk_inside_segments.png)

**Insight 03:** December brought a new fraud pattern, and nothing in the transactions shows it.
From 1 December, the online shops at 20-21h go from 0% fraud to 55-59%, and at 22-23h from about 30% to 59-67%. Other merchants do not change. The mix of transactions is the same as in every other month, so the change appears only in the labels.

![Fraud rate by evening hour for online shops and other merchants, December against January to November](img/december_online_evening.png)

# **5. Machine learning model applied**
The candidates were compared with cross-validation in time: for each month from July to November, train on all earlier months and validate on that month. The choosing metric is the PR-AUC (area under the precision-recall curve), since with 3.9% of fraud a model that flags nothing is 96% accurate. Precision and recall are measured with every method flagging as many transactions as the business rule does.

| Model name | PR-AUC (std) | ROC-AUC | Precision | Recall |
|-----------|---------|---------|---------|---------|
| Gradient boosting (HistGradientBoosting, default settings) | 0.678 (0.018) | 0.985 | 67.8% | 57.6% |
| Business rule (in pattern A, B or C, new devices first) | 0.503 (0.016) | 0.976 | 64.1% | 54.5% |
| Logistic regression | 0.263 (0.014) | 0.885 | 34.9% | 29.6% |

Three tuned variants of the gradient boosting were tested. The best one gains 0.0003 of PR-AUC, so the default settings were kept.

# **6. Machine learning model performance**
The chosen model is the **gradient boosting**. It beats the business rule in each of the five validation months, by 0.17 to 0.18 of PR-AUC. Logistic regression loses even to the rule, because the fraud is an interaction of hour, merchant and city that a linear model cannot express.

| Set | Period | Transactions | Fraud rate | Model PR-AUC | Rule PR-AUC |
|-----------|---------|-----------|---------|---------|---------|
| Cross-validation (5 months) | 07/2025 to 11/2025 | - | - | 0.678 | 0.503 |
| Validation | 11/2025 | 43,040 | 3.67% | 0.658 | 0.490 |
| Test (held out, scored once) | 12/2025 | 44,451 | 5.42% | 0.627 | 0.470 |

The model keeps its lead over the rule on the unseen month, but it does not catch the new December pattern: the 446 frauds of pattern D (18.5% of December's frauds) get a mean score of 0.0005, because nothing like them exists from January to November. Without those rows the December PR-AUC is 0.717.

The scores work as probabilities: over November the mean score is 3.76% and the actual fraud rate is 3.67%.

# **7. Business results**
With a wrong block costing R$10, the cheapest threshold on November is **0.25**: block when the fraud probability is at least 25%.

| Option (November 2025) | Blocks per day | Frauds caught | Legitimate transactions blocked | Total cost |
|--------|-----------|-----------|------------|--------------|
| No screening | 0 | 0 of 1,580 | 0 | R$48,228 |
| Rule: every pattern | 160 | 1,580 (100%) | 3,227 | R$32,270 |
| Rule: patterns and new device | 45 | 850 (53.8%) | 502 | R$27,094 |
| Model, threshold 0.25 | 85 | 1,287 (81.5%) | 1,263 | R$21,950 |

The model catches **81.5% of the frauds** while blocking **3.0% of the legitimate transactions**, and about half of what it blocks is fraud (precision of 50.5%). Its cost is **19% below the best rule** and 54% below no screening.

On December, the held-out month, it catches 65.7% of the frauds with a precision of 57.3%, at a cost of R$37,793 against R$73,434 with no screening and R$45,825 for the rule.

The R$10 is an assumption, and the threshold follows it: at R$20 per wrong block the cheapest threshold is 0.45 (59.1% of the frauds caught), at R$5 it is 0.13 (97.0%). The model costs less than no screening in every scenario tested, from R$1 to R$50.

For the delivery, the model was retrained on all of 2025 and blocks 2,774 of the 44,451 January transactions (6.24%, about 89 a day); 2,759 of them fall inside patterns A to C. January has no labels, so there is no measured result for it: the performance declared is the one on November and December.

![Share of January 2026 transactions flagged in each hour, next to the 2025 fraud rate of the same hour](img/january_flags_by_hour.png)

# **8. Conclusions**
The model does what was asked: it classifies every January transaction and, on months it did not train on, costs less than no screening and less than a business rule built from the same findings.

The limits found are part of the result:
- **A new fraud pattern is invisible until it is labeled.** In January, the online shops at 20-21h get a mean probability of 3.8% and only 2.0% are blocked. If the December pattern continues, those frauds are missed.
- **Automatic blocking has a ceiling.** The highest score in November is 0.894. If at least 80% of the blocks must be fraud, the model stops only 13.7% of the frauds.
- **The threshold rests on a cost the data does not have.** The R$10 per wrong block has to be confirmed by the business.
- **The data looks synthetic,** so every number here has to be validated again on real transactions.

# **9. Lessons learned**
- Build the simple business rule first and use it as the baseline: it shows how much of the result is the model and how much was already in the findings.
- Check an apparent effect inside groups of another feature before keeping it. Temperature was the city, and the client's unusual amount was the amount itself.
- Validate in time and over several months. A single validation month can mislead: the PR-AUC went from 0.707 in July to 0.658 in November.
- A feature built with care can still be useless. The client history was built without leakage and then dropped, because it added nothing.
- The threshold is a business decision. The model gives the ranking, and the cost of each kind of error gives the cut.

# **10. Next steps to improve**
**1.** Confirm the cost of a wrong block with the business and reset the threshold.

**2.** Follow the fraud reports from online shops in the evening during the first weeks of January, and retrain as soon as those labels arrive.

**3.** Retrain on a schedule and monitor the block rate and the mean score, since a new pattern is only learned after it is labeled.

**4.** Make the threshold depend on the amount: blocking when the expected loss exceeds the expected cost of a wrong block lowered the November cost from R$21,950 to R$20,298 with about the same number of blocks.

# **Repository**
- [notebook.ipynb](notebook.ipynb): the whole project, from data description to the January classification, with all outputs saved.
- [presentation.pdf](presentation.pdf): the slides with the findings and the results.
- [january_2026_predictions.csv](january_2026_predictions.csv): the January 2026 transactions with a fraud probability and a decision for each one.
- [data/](data): the 2025 history and the January 2026 transactions.
- [img/](img): the notebook's charts used in this README and in the presentation.
- [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock): the environment, managed with `uv` (Python 3.12).

The data is included, so the notebook can be rerun from top to bottom: `uv sync`, then `uv run jupyter lab`.
