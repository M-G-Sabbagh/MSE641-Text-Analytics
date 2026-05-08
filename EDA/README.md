# Exploratory Data Analysis

A short pre-modelling pass over the training and validation splits of the SemEval 2023 Clickbait Spoiling corpus. Two questions are answered here.

1. **Is the label distribution balanced?** The three spoiler types are not equally represented. `phrase` and `passage` each cover roughly 40% of the training data, while `multi` accounts for only about 17%. This imbalance is the reason the Task 1 classifier is selected on macro-F1 rather than accuracy.
2. **How long are the inputs and targets?** The histograms in [`histograms.png`](histograms.png) show character-length distributions for `postText`, `targetParagraphs`, and the human-extracted `spoiler`. Posts are short and roughly bell-shaped (most fall between 20 and 120 characters). Articles are heavily right-skewed (the bulk are below 5,000 characters but a long tail reaches past 100,000). Spoilers are also right-skewed but much shorter, with most below 200 characters.

The practical consequence is that a 512-token budget for the input is enough to capture the full post and title every time, and the bulk of useful article context most of the time, while keeping the model trainable on a single A100.

## Files

- `EDA.ipynb` runs the class-balance check and produces the histograms.
- `histograms.png` is the pre-rendered figure (so the notebook does not need to be re-executed for the figure to appear in the README).

## Running

The notebook expects the SemEval `train.jsonl` and `val.jsonl` files. Update the `TASK1_PATH` constant in the first cell to point to the directory that holds them, then run the cells top to bottom.
