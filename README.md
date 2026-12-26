# Machine Learning Case Studies

Four short, reproducible notebooks covering clustering, regression and text classification. Each one also checks whether its result can be trusted: leakage checks, comparison against simple baselines, and splits that match how the model would actually be used.

| # | Notebook | Technique | Result |
|---|----------|-----------|--------|
| 1 | [Customer segmentation](notebooks/01_customer_segmentation.ipynb) | K-Means, elbow + silhouette | 5 named segments (silhouette 0.555), each with a marketing action |
| 2 | [Power usage regression](notebooks/02_power_usage_regression.ipynb) | Linear regression, time-based split | MAE 16.9 kWh vs 19.3 for the best baseline; found and removed a leaking column |
| 3 | [Ticket classifier: a leakage case study](notebooks/03_ticket_classifier_leakage.ipynb) | TF-IDF + linear models, repeated CV | Reported 100% accuracy was leakage; honest score 89% ± 9% |
| 4 | [SMS spam detection](notebooks/04_sms_spam_classifier.ipynb) | TF-IDF + logistic regression | Spam precision 93.8%, recall 91.6% on a held-out test set of real SMS |

![Customer segments](images/01_segments.png)

## What each notebook shows

**1. Customer segmentation.** Mall customers clustered on income and spending score. K is chosen with two methods that agree (K = 5), and each cluster gets a name from its averages, such as "Careful high earners: high income, low spending", plus a suggested action.

**2. Power usage regression.** Hourly usage for one year. The model trains on January-October and is tested on November-December, so it never sees the future. A column named `Previous_Usage` correlated 0.998 with the target, but only 0.035 with the real previous hour: it was a noisy copy of the answer, so it is excluded. Building type explains about 90% of the variance; hour of day adds a little and weather adds nothing. *The dataset is synthetic practice data.*

**3. Ticket classifier.** The first version reported 100% accuracy. The 200 rows held only 39 unique messages, so every test message was also in training. After removing duplicates and using repeated stratified 5-fold cross-validation, the honest accuracy is 89% (majority baseline: 49%). *Synthetic practice data.*

**4. SMS spam detection.** 5,574 real SMS messages (5,171 after removing duplicates, done before splitting). Three models are compared with cross-validation on the training set only; logistic regression wins (CV F1 0.951). On the untouched test set it catches 120 of 131 spam messages and wrongly flags 8 of 904 real ones. The notebook also looks at the mistakes.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
jupyter lab notebooks/
```

The data is in `data/`, charts are written to `images/`, the trained spam model to `models/` and the segment list to `outputs/`.

## Data sources

| File | Source |
|------|--------|
| `mall_customers.csv` | *Mall Customer Segmentation Data*, a public practice dataset widely shared on Kaggle |
| `power_usage_synthetic.csv` | Synthetic hourly practice data (2023) |
| `support_tickets_synthetic.csv` | Synthetic practice data |
| `sms_spam_collection.tsv` | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), UCI Machine Learning Repository, CC BY 4.0. Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. (2011), *Contributions to the Study of SMS Spam Filtering: New Collection and Results*, ACM DocEng '11 |
