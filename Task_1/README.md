# Task 1, Spoiler-Type Classification

Fine-tuning **RoBERTa-base** to predict the spoiler type of a clickbait post. The output is one of three labels.

| Label | What it means | Share of training data |
| --- | --- | --- |
| `phrase` | A short phrase from the article (often a few words) | ~43% |
| `passage` | A longer span or paraphrase that needs sentences of context | ~40% |
| `multi` | Several non-consecutive pieces of text combined | ~17% |

Macro-F1 on the official Kaggle leaderboard is **0.7958**, against a naive-baseline F1 of 0.2085 (the baseline always predicts `passage`).

## Approach

The post text, target title, and target paragraphs are each normalized to a single string and joined with `[SEP]` separators, producing one long sequence per example. RoBERTa's tokenizer truncates and pads to a maximum length of 512 tokens. The pooled `[CLS]` representation is passed through a linear head of size `hidden_dim x 3`, and the model is trained with cross-entropy loss.

Training uses Hugging Face's `Trainer`, with the validation set evaluated every 400 steps and the checkpoint with the highest macro-F1 reloaded at the end.

| Hyperparameter | Value |
| --- | --- |
| Base model | `roberta-base` (~125M parameters) |
| Max sequence length | 512 tokens |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Epochs | 6 |
| Best-model selection | macro-F1 on validation |

The training-loss / validation-F1 curve in [the report](../docs/Report.pdf) shows that validation F1 peaks at step 1200 (3 epochs); validation loss starts climbing afterwards while training loss continues to fall, indicating mild overfitting after epoch 3.

## Files

- `Task1_Training.ipynb` fine-tunes the classifier and saves the best checkpoint.
- `Task1_Inference.ipynb` loads the trained classifier and writes a Kaggle submission CSV (two columns, `id` and `spoilerType`).
- `sample_prediction_task1.csv` is the actual 400-row submission produced for Kaggle, included as a reference for the expected format.

## Running

Both notebooks expect the same `BASE` path containing `train.jsonl`, `val.jsonl`, and `test.jsonl`. Update the path constant at the top of each notebook, then run the training notebook end-to-end before running the inference notebook.
