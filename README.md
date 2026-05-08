# Clickbait Spoiling with Transformers

A transformer-based system for the **SemEval 2023 Clickbait Spoiling** challenge. Given a clickbait social-media post and the article it links to, the system predicts what kind of spoiler would satisfy the reader (Task 1) and then generates that spoiler (Task 2).

The pipeline classifies the spoiler type with a fine-tuned **RoBERTa-base** model and then routes the input to one of two generators. Short, span-like answers go to a fine-tuned **BERT-base question-answering** model. Longer, paraphrased answers go to a fine-tuned **BART-large** abstractive summarizer.

> **TL;DR.** F1 of **0.7958** on Task 1 (vs. baseline 0.2085) and METEOR of **0.4057** on Task 2 (vs. baseline 0.0924) on the official Kaggle leaderboard.

## Results

| Task | Metric | Naive Baseline | This Project | Lift |
| --- | --- | --- | --- | --- |
| Task 1, spoiler-type classification | F1 (macro) | 0.2085 | **0.7958** | +281% |
| Task 2, spoiler generation | METEOR | 0.0924 | **0.4057** | +339% |

Both scores come from the official Kaggle leaderboards for the [Task 1](https://www.kaggle.com/competitions/task-1-clickbait-detection-msci-641-s-25) and [Task 2](https://www.kaggle.com/competitions/task-2-clickbait-detection-msci-641-s-25) competitions. The baselines are the naive scripts provided by the course (predict every example as `passage` for Task 1, return the article title as the spoiler for Task 2). Their code is preserved in [`baselines/`](baselines/) for reference.

## Architecture

![Pipeline architecture](docs/architecture.png)

The system is a two-stage pipeline. Stage 1 is a 3-way classifier built on RoBERTa-base. Its prediction routes each test example to one of two stage-2 generators, chosen to fit the linguistic shape of the expected output.

1. **Stage 1, spoiler-type classification.** Inputs are the clickbait `postText`, the linked-page `targetTitle`, and the cleaned `targetParagraphs`, joined with `[SEP]` tokens and truncated to 512 tokens. The `[CLS]` representation feeds a linear head that outputs probabilities over `phrase`, `passage`, and `multi`. Trained for 6 epochs with AdamW (`lr=2e-5`, `weight_decay=0.01`, batch size 8). Best checkpoint selected on validation macro-F1.
2. **Stage 2a, extractive question answering for `phrase` and `multi`.** A BERT-base QA head predicts start and end token indices over the same concatenated context. Trained for 2 epochs with mixed precision (`lr=5e-5`, batch size 4). Used when the spoiler is expected to be a literal span of the article.
3. **Stage 2b, abstractive summarization for `passage`.** BART-large is fine-tuned as a sequence-to-sequence model with the article as source and the human spoiler as target. Trained for 3 epochs with mixed precision (`lr=5e-5`, batch size 2). Used when the spoiler typically paraphrases or stitches together multiple sentences.

The motivation for the hybrid design is in the data itself. The exploratory analysis (see [`EDA/`](EDA/)) shows that `phrase` and `multi` spoilers are short and almost always copied verbatim from the article, which makes them well suited to span extraction. `passage` spoilers, on the other hand, can run to over a thousand characters and frequently rephrase the source, which favours an abstractive model.

## Repository structure

```
.
├── README.md                       <- you are here
├── LICENSE                         <- MIT
├── requirements.txt                <- pinned-version dependencies
├── .gitignore
│
├── docs/
│   ├── Report.pdf                  <- full ACL-style write-up
│   ├── architecture.png            <- pipeline figure used above
│   └── eda_histograms.png          <- text-length distributions
│
├── EDA/
│   ├── EDA.ipynb                   <- class balance + length histograms
│   ├── histograms.png              <- pre-rendered figure
│   └── README.md
│
├── Task_1/
│   ├── Task1_Training.ipynb        <- fine-tune RoBERTa-base
│   ├── Task1_Inference.ipynb       <- predict spoiler type on test set
│   ├── sample_prediction_task1.csv <- example submission (400 rows)
│   └── README.md
│
├── Task_2/
│   ├── Task2_Training.ipynb        <- fine-tune BERT-QA + BART-large
│   ├── Task2_Inference.ipynb       <- routed extraction / generation
│   ├── sample_prediction_task2.csv <- example submission (400 rows)
│   └── README.md
│
└── baselines/                      <- naive baselines (course-provided)
    ├── Task_1/
    │   ├── naive_baseline_task1.py <- always predicts "passage"
    │   └── convert_task1_to_csv.py
    └── Task_2/
        ├── naive_baseline_task2.py <- returns targetTitle as spoiler
        └── convert_task2_to_csv.py
```

## Setup

The notebooks were developed and trained on Google Colab with an NVIDIA A100 GPU. They run unchanged on any environment that has a recent CUDA-capable GPU and the dependencies in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/M-G-Sabbagh/MSE641-Text-Analytics.git
cd MSE641-Text-Analytics
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

The dataset is the SemEval 2023 Clickbait Spoiling corpus (3,200 train, 400 validation, 400 test). It is **not** redistributed in this repo. Download `train.jsonl`, `val.jsonl`, and `test.jsonl` from either Kaggle competition page above and place them in a `data/` directory at the repo root, then update the `BASE` / `TASK1_PATH` constant in each notebook to point to it.

## Reproducing the results

The pipeline is run as four notebooks in sequence.

1. **EDA** ([`EDA/EDA.ipynb`](EDA/EDA.ipynb)). Class-balance check and text-length histograms. Useful for understanding why a `max_length` of 512 tokens is a reasonable budget.
2. **Task 1 training** ([`Task_1/Task1_Training.ipynb`](Task_1/Task1_Training.ipynb)). Fine-tunes RoBERTa-base for 6 epochs and saves the best checkpoint by validation macro-F1.
3. **Task 1 inference** ([`Task_1/Task1_Inference.ipynb`](Task_1/Task1_Inference.ipynb)). Runs the trained classifier on `test.jsonl` and writes a Kaggle-format CSV.
4. **Task 2 training and inference** ([`Task_2/Task2_Training.ipynb`](Task_2/Task2_Training.ipynb) followed by [`Task_2/Task2_Inference.ipynb`](Task_2/Task2_Inference.ipynb)). Fine-tunes both the BERT-QA model and the BART-large summarizer, then runs the routed inference using Task 1 predictions to choose between them per example.

The full ACL-formatted write-up is in [`docs/Report.pdf`](docs/Report.pdf) and contains the full hyperparameter table, training-loss curves, and the error analysis.

## Background

Clickbait posts manufacture curiosity by withholding the payoff of an article. Spoiling is the inverse problem of producing a short text that resolves that curiosity, so a reader can decide whether the article is worth their attention. The SemEval 2023 Clickbait Spoiling shared task formalised the problem with two subtasks, classification of the spoiler type and generation of the spoiler text, both grounded in a corpus of real social-media posts and their cleaned linked articles ([Hagen et al., 2022](https://arxiv.org/abs/2203.10282)).

Several design choices in this project draw directly on prior work. RoBERTa is used for classification because of its consistent gains over BERT on sentence-level benchmarks ([Liu et al., 2019](https://arxiv.org/abs/1907.11692)). The extractive QA head follows the SQuAD-style start-and-end-token formulation ([Devlin et al., 2018](https://arxiv.org/abs/1810.04805); [Rajpurkar et al., 2016](https://aclanthology.org/D16-1264/)). BART is a natural fit for the abstractive branch because it is pretrained as a denoising autoencoder and excels at sequence-to-sequence generation ([Lewis et al., 2020](https://aclanthology.org/2020.acl-main.703/)).

## Key references

- Devlin, Chang, Lee & Toutanova (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Lewis et al. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation.* [ACL 2020](https://aclanthology.org/2020.acl-main.703/)
- Rajpurkar, Zhang, Lopyrev & Liang (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* [EMNLP 2016](https://aclanthology.org/D16-1264/)
- Hagen, Fröbe, Jurk & Potthast (2022). *Clickbait Spoiling via Question Answering and Passage Retrieval.* [ACL 2022](https://arxiv.org/abs/2203.10282)

## Author

**Maryam Ghorbansabagh**, University of Waterloo. Project completed for MSE 641 (Text Analytics), Spring 2025. Full write-up in [docs/Report.pdf](docs/Report.pdf).

## License

Released under the [MIT License](LICENSE). The underlying SemEval 2023 Clickbait Spoiling dataset is governed by its own competition terms.
