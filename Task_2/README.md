# Task 2, Spoiler Generation

Generating the actual spoiler text for a clickbait post. This is a hybrid system that uses two fine-tuned models, dispatched based on the spoiler type predicted by the [Task 1 classifier](../Task_1/).

METEOR on the official Kaggle leaderboard is **0.4057**, against a naive-baseline METEOR of 0.0924 (the baseline returns the article title as the spoiler).

## Why two models

The training data for spoilers has a bimodal character. About 60% of examples (`phrase` and `multi`) are spoilers that exist verbatim somewhere in the article; the remaining ~40% (`passage`) are longer and frequently paraphrased. Span extraction is the natural fit for the first group and abstractive generation for the second.

## Routing

For each test example, the predicted spoiler type from Task 1 chooses which generator to use.

| Predicted type | Generator | Why |
| --- | --- | --- |
| `phrase` or `multi` | BERT-base extractive QA | Short, span-like answers that should be copied directly from the article. |
| `passage` | BART-large abstractive summarizer | Longer, paraphrased answers that synthesise across sentences. |

If the chosen generator returns an empty string, the pipeline falls back to `"N/A"` so the submission stays well-formed.

## Models

### BERT-base extractive QA

The post, title, and article paragraphs are joined with `[SEP]` separators. A SQuAD-style head predicts the start and end token indices of the spoiler span in this concatenated context. Training labels come from the first `spoilerPositions` entry of each training example; multi-span ground truths are folded in by taking the first span (the report describes the trade-offs).

| Hyperparameter | Value |
| --- | --- |
| Base model | `bert-base-uncased` |
| Batch size (train / eval) | 4 / 8 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Epochs | 2 |
| Mixed precision | fp16 enabled |

### BART-large abstractive summarizer

The same `[SEP]`-joined context is the encoder input. The decoder target is `humanSpoiler` if available and otherwise the extractive `spoiler` field, with list-valued spoilers flattened to a single string. Training is a standard sequence-to-sequence cross-entropy fit; inference uses beam search with width 4 and a 64-token cap on the output.

| Hyperparameter | Value |
| --- | --- |
| Base model | `facebook/bart-large` |
| Source / target max length | 512 / 128 tokens |
| Batch size (train / eval) | 2 / 4 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Epochs | 3 |
| Mixed precision | fp16 enabled |
| Inference | greedy plus 4-beam search |

## Files

- `Task2_Training.ipynb` fine-tunes both the QA head and the BART summarizer, saving each to its own output directory.
- `Task2_Inference.ipynb` loads both trained models, joins the test set with the Task 1 predictions, runs the routed generation, and writes a Kaggle submission CSV (two columns, `id` and `spoiler`).
- `sample_prediction_task2.csv` is the actual 400-row submission produced for Kaggle, included as a reference for the expected format.

## Running

The Task 1 inference notebook must be run first because the Task 2 inference cell merges its output CSV with the test set. Update the `BASE` path constant at the top of each notebook, then run the training notebook end-to-end, followed by the inference notebook.
