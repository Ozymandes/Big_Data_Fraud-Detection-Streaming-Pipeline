# Catching Credit Card Fraud with a "Fake" Streaming Pipeline

The pipeline simulates a real-world streaming environment by processing data in time-ordered chunks. It uses MD5 checksums to filter out duplicates and trains a Machine Learning classifier to catch fraudulent transactions.

**Pipeline Architecture:** Dataset → Fake Streaming → ETL → Checksum Validation → Modeling → Evaluation

---

## The Data

I used the Credit Card Fraud Detection dataset from ULB (via Kaggle). It contains roughly 284,800 anonymized transactions spanning two days in September 2013.

Features include 28 PCA-projected components (V1–V28), the `Time` elapsed since the first transaction, the transaction `Amount`, and a binary `Class` target where `1` indicates fraud.

**Class Imbalance:** Fraud accounts for just **0.173%** of all records. This severe imbalance drives several of the modeling decisions outlined below.

---

## How the Pipeline Works

### 1. Splitting the Data
To simulate streaming data, I sorted the CSV by time and partitioned it into 10 equal-sized chunks (around 28,480 rows each). To verify the cross-chunk deduplication logic, 50 random rows from Chunk 2 were deliberately copied and injected into Chunk 7.

### 2. HDFS Layout
I set up a dedicated directory tree in HDFS (`/user/<user>/fake_streaming/`) to separate concerns. By isolating raw inputs, processed data, duplicates, checksums, and models into their own folders, the ML modeling stage can cleanly read all required data from the `processed/*` directory.

### 3. Streaming ETL and Deduplication
Instead of using Spark Structured Streaming, the pipeline uses a driver loop that iterates through the chunks one by one to simulate sequential arrival. This avoids the overhead of watermarks and checkpoints for this specific task.

For each chunk, the pipeline:
1. **Reads the CSV** using an explicit schema to prevent inference drift as chunks change.
2. **Cleans the data:** Drops nulls, filters for positive `Amount` and `Time` values, and derives an `hour` feature from the timestamp.
3. **Generates an MD5 Checksum:** The original columns are concatenated with a `|` delimiter and hashed. The delimiter is necessary to prevent collisions (e.g., `"12" + "34"` vs `"1" + "234"`). Derived features like `hour` are excluded so the hash tracks the row identity rather than the ETL output.
4. **Filters Duplicates:** Duplicates within the chunk are dropped first. The chunk is then checked against a running `seen` set of hashes to separate new rows from cross-chunk duplicates.
5. **Saves the Results:** New records are written to the `processed/` folder, and duplicates are written to the `duplicates/` folder.

After all chunks are processed, the pipeline writes a final manifest of 283,726 unique checksums to act as an integrity audit trail.

---

## Modeling and Evaluation

For the machine learning phase, I built a Spark ML Pipeline consisting of: 
`VectorAssembler` to `StandardScaler` to `LogisticRegression`

I trained the model on a random 80/20 split. Because of the extreme class imbalance, I applied a `weight` column. Since legitimate transactions outnumber fraud by about 480 to 1, the model penalizes missed fraud proportionally higher than false positives.

### Results (Test Set of 56,291 rows)

| Metric | Score |
| :--- | :--- |
| **AUC-ROC** | 0.9747 |
| **AUC-PR** | 0.6176 |
| **Weighted F1** | 0.9915 |

**Confusion Matrix:**
* **True Positives:** 77
* **False Positives:** 809
* **False Negatives:** 6
* **True Negatives:** 55,399

**Analysis:** The model caught **92.8%** of the fraud (77 out of 83 cases) alongside 809 false positives. Given that a missed fraudulent charge generally costs more than a flagged transaction, this is a reasonable starting trade-off. In a production environment, the decision threshold would be tuned against the business's review capacity to optimize precision.

---

## Key Design Decisions

* **Driver-side `set` vs. Spark DataFrame for Deduplication:** Using Spark (`union`/`distinct`/`cache`) to track running checksums generated an unbounded query plan that caused an Out-Of-Memory error at Chunk 7. Since 285k MD5 hashes require only ~15 MB, switching to a standard Python `set` on the driver provided `O(1)` lookups without shuffles. Spark handles parallel ETL, while the driver handles the in-memory lookup.
* **Class Weights vs. SMOTE:** Undersampling discards majority-class signal. SMOTE is risky here because the original features are already PCA-projected, meaning the original geometry is lost. Class weights rebalance the loss function without altering the underlying data.
* **AUC-PR over AUC-ROC:** With a 0.17% target class, AUC-ROC is highly inflated. AUC-PR tracks the actual signal in the minority class, making it a much more informative metric for this dataset.

---

## Data Quirks Discovered

The checksum logic identified ~1,031 duplicates naturally occurring in the raw Kaggle dataset, in addition to the 50 injected ones. This is a documented quirk of the source data. The integrity check removed roughly 0.4% of the raw records, including 19 fraud rows that were exact repeats, before modeling began.

---

## Reproduction

From the project root (ensure Hadoop is running and `HADOOP_CONF_DIR` is set):

```bash
# 1. Split the data
python scripts/stage1_split.py

# 2. Set up the HDFS environment
bash scripts/stage2_hdfs.sh

# 3. Run the streaming ETL pipeline
spark-submit --driver-memory 2g scripts/stage3_streaming_etl.py

# 4. Train and evaluate the model
spark-submit --driver-memory 2g scripts/stage4_modeling.py
```

*Outputs will land in HDFS under `/user/$(whoami)/fake_streaming/`. The saved model (`model/lr_pipeline/`) and the metrics (`metrics/`) are your final deliverables.*

## Limitations and Next Steps

1. **Time-ordered splitting:** Currently, the train/test split is random. In reality, a model cannot look at future transactions to learn about past ones. A leave-the-future-out evaluation would provide a stricter, more realistic test.
2. **Algorithm Upgrades:** `LogisticRegression` served as a solid baseline, but substituting a `RandomForestClassifier` or `GBTClassifier` would likely improve the AUC-PR score by 3–5 points at the cost of training time.