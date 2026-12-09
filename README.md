# CSC413 Steam Review Recommendation

## Introduction

We predict whether a reviewer recommends a Steam game from the review text.
We compare a single-layer LSTM with unigram TF-IDF and logistic regression.
Both models use the same data splits and up to the first 256 tokens per review.

## Run the project

Run the commands from the repository root. The verified CPU setup uses Python
3.15.2, PyTorch 2.15.0, and scikit-learn 1.9.1.

1. Create a virtual environment and install the dependencies.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   Use `python3` to create the environment if your system uses that command.
   In Windows PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`.

2. Download the [Steam Reviews dataset](https://www.kaggle.com/datasets/andrewmvd/steam-reviews),
   extract `dataset.csv`, and place it at `data/dataset.csv`. Allow several GB
   for the source CSV, cleaning cache, and cleaned CSV. The source CSV used in
   the recorded run has SHA-256
   `a2ef7dc2e98f099f4066067e3aed770cdae0aed133b4acef1aa0a6c7917c04ef`.

3. Run data preparation, training, and evaluation for both models.

   ```bash
   python run_pipeline.py --device cpu
   ```

The script writes the prepared splits to `data/partitions/` and the fitted
models and training history to `outputs/`. The held-out metrics and confusion
matrices are in `outputs/test_metrics.json`, and the learning curve is in
`outputs/training_curve.png`. Git ignores the data and generated outputs.

To reuse existing splits and write a new run to a fresh output directory:

```bash
python run_pipeline.py --device cpu --skip-cleaning --skip-prepare --output-dir outputs/another_run
```

After the first run, try a new review with each model:

```bash
python -m experiments.inference.predict --text "Fun combat, but constant crashes make it hard to recommend."
python -m experiments.inference.predict --model tfidf --text "Fun combat, but constant crashes make it hard to recommend."
```

## Data

The dataset comes from Antoni Sobkowicz’s [Steam Review Dataset (2017)](https://doi.org/10.5281/zenodo.1000885).
We use the review text as input and map the recorded recommendation to label
`1` (recommended) or `0` (not recommended). Cleaning lowercases the reviews,
collapses whitespace, removes empty and conflicting-label texts, and keeps
one row per remaining normalized text. This leaves 4,438,439 of the original
6,417,106 reviews.

We sample 100,000 cleaned reviews by label with seed 413. Identical encoded
inputs stay in the same partition, and the LSTM vocabulary and TF-IDF
vectorizer are fitted on the training set.

| Split | Reviews | Not recommended | Recommended |
| --- | ---: | ---: | ---: |
| Training | 80,030 | 14,781 | 65,249 |
| Validation | 9,982 | 1,844 | 8,138 |
| Held-out test | 9,988 | 1,844 | 8,144 |
| **Total** | **100,000** | **18,469** | **81,531** |

## Model

![LSTM forward pass from token IDs through embeddings, the recurrent layer, dropout, a linear output, and sigmoid](figures/architecture.svg)

The LSTM reads learned 128-dimensional embeddings in token order. A single
128-unit recurrent layer produces the final valid hidden state, which passes
through dropout of 0.3 during training and a linear layer to produce one
logit. Packed sequences exclude padding. At evaluation time, a sigmoid
converts the logit to a probability, and a score of at least 0.5 predicts
recommended.

| Component | Trainable parameters |
| --- | ---: |
| Embedding table (20,002 tokens × 128 dimensions) | 2,560,256 |
| LSTM layer (four gates, each with input and recurrent weights and two bias vectors) | 132,096 |
| Output layer (128 weights and one bias) | 129 |
| **Total** | **2,692,481** |

The TF-IDF baseline uses unigram features with logistic regression
(`C=1.0`, `solver=lbfgs`, and `max_iter=1000`). Using the same truncated
review text gives both models access to the same text.

## Training

We used the proposed LSTM size, dropout, and Adam learning rate of 0.001,
with batches of 64 and unweighted binary cross-entropy on logits. The
uninterrupted CPU run trained for five epochs with seed 413 and selected
epoch 4, which had the highest validation macro-F1 (0.8280). Early stopping
used a patience of two epochs. Validation loss
was lowest at epoch 3 and then rose while training loss continued to fall,
suggesting some overfitting late in training.

A separate CPU run restarted Adam and changed the seed to 414 after epoch 1.
It selected epoch 5 with a validation macro-F1 of 0.8307. The learning rate,
dropout, and model size were fixed for this training schedule comparison.

In separate validation-only GPU trials, we changed one setting at a time
on the same training and validation splits. The control (learning rate
0.001 and dropout 0.3) reached 0.8266 validation macro-F1. Learning rates of
0.0005 and 0.002 gave 0.8068 and 0.8283, respectively. Increasing dropout to
0.5 at the original learning rate gave 0.8325. The trials used seed 413,
batches of 64, and a five-epoch limit.

To repeat a trial, use the prepared splits and a CUDA environment with PyTorch
2.10.0+cu128. In a local copy, change `LEARNING_RATE` in
`experiments/training/train_lstm.py` for the learning-rate trials or the dropout
probability in `experiments/models/lstm.py` for the dropout trial. Use a fresh
run directory for each setting.

```bash
python -m experiments.training.train_lstm --device cuda --epochs 5 --run-dir outputs/tuning_trial
```

![CPU training and validation curves over five epochs, with epoch 4 marked at the peak validation macro-F1](figures/training_curve.png)

## Results

Macro-F1 gives equal weight to both classes, which matters because 81.5% of
the reviews are recommended. The LSTM results and test examples use the
epoch 4 checkpoint marked on the CPU training curve.

| Model | Accuracy | Macro-F1 | Not-recommended recall | Not-recommended precision |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 88.82% | 0.7861 | 53.47% | 79.20% |
| LSTM (CPU epoch 4) | 89.63% | 0.8239 | 69.14% | 73.19% |

The LSTM found 289 more not-recommended reviews than TF-IDF and incorrectly
flagged 208 more recommended reviews. That means fewer missed negative
recommendations and more false flags for someone screening reviews to check.
The earlier GPU epoch 5 run started on CPU and restarted Adam when it moved
to CUDA after the first epoch.

### Test examples

Both reviewers selected not recommended. The scores are the LSTM’s predicted
probabilities of recommendation.

| Example | Reviewer label | Predicted label | P(recommended) |
| --- | --- | --- | ---: |
| Correct | Not recommended | Not recommended | 13.27% |
| Incorrect | Not recommended | Recommended | 92.01% |

**Correct prediction**

> the game is fun, but […] the game crashing towards the end of the story means i can't recommend it.

The model agrees with the reviewer on a review that starts with praise and
ends with an explicit negative verdict.

**Incorrect prediction**

> good game but it's difficult and have bugs and a lot of crushes

The model predicts recommended on a short review that mixes praise with
criticism. The example illustrates why an opening compliment can be a poor
signal of the recommendation label.

## Ethical Consideration

Using the classifier to prioritize reviews for moderation or support could
bury legitimate criticism when it misclassifies a negative recommendation.
The same games can appear across the data splits, so using the system on
unseen titles would require a separate evaluation. Decisions about review
credibility or a game's quality require other evidence.

## Authors

- **Jonathan Zhang** worked on data preparation, tokenization, TF-IDF, and the pipeline.
- **Jason Li** worked on the LSTM architecture, inference, architecture figure, and results.
- **Nikita Snahovskyy** worked on LSTM training, checkpointing, evaluation, and plotting.
