# Naive Baselines

These are the trivial baselines provided by the MSE 641 course, kept here so the README can quote a credible "starting point" number to compare against. Both scripts read the test JSONL, write a JSONL of predictions, and convert that JSONL to a Kaggle-format CSV.

| Task | Baseline strategy | Score |
| --- | --- | --- |
| 1 | Predict `passage` for every example | F1 = 0.2085 |
| 2 | Return the article's `targetTitle` as the spoiler | METEOR = 0.0924 |

Both numbers are taken from successful Kaggle submissions of the unmodified scripts. The fine-tuned models in [`../Task_1/`](../Task_1/) and [`../Task_2/`](../Task_2/) outperform these baselines by large margins (see the [main README](../README.md#results) for the comparison).

## Running

```bash
# Task 1
cd baselines/Task_1
python naive_baseline_task1.py --input ../../data/test.jsonl --output classification_result.jsonl
python convert_task1_to_csv.py
# Output, task1_submission.csv

# Task 2
cd ../../baselines/Task_2
python naive_baseline_task2.py --input ../../data/test.jsonl --output spoiler_result.jsonl
python convert_task2_to_csv.py
# Output, task2_submission.csv
```

These scripts only need pandas; no GPU and no transformer libraries are required.
