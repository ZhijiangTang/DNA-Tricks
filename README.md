# DNA-Tricks

Author's implementation of *In Search of Lost DNA Sequence Pretraining*.

[🧭 Quick Start](#quick-start) · [📖 Method and Code](#method-and-code) · [📊 Evaluation](#evaluation)

### Introduction

How do benchmark selection, masking and vocabulary construction affect DNA sequence pretraining?
**DNA-Tricks** studies these choices through three components.

1. **Dataset selection** screens downstream benchmarks for stability, pretraining benefit and performance across pretraining data scales.
2. **Guiding tasks** separate the positions hidden from the encoder from those scored by the main objective. Complementary strand prediction (CSP) adds supervision on visible tokens.
3. **Vocabulary construction** examines how replacing selected tokens affects prediction on the remaining vocabulary.

### Quick Start

##### Step 0. Prepare the environment

Run the following commands from the repository root. We tested the CPU workflow on macOS arm64 with Python 3.9 and PyTorch 2.8.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

##### Step 1. Screen downstream datasets

```bash
python dataset/select.py --scores examples/scores.csv
```

Use the [example CSV](examples/scores.csv) to check the input format, then supply your own scores.
Each row represents one dataset. Use higher-is-better scores on a common scale.

| Columns | Description |
| --- | --- |
| `dataset` | Dataset identifier |
| `run1`, `run2`, `run3` | Scores from three repeated runs |
| `baseline` | Best score from training from scratch |
| `small`, `large` | Scores at two increasing pretraining data scales |

The script estimates the stability threshold across the full candidate pool.
It retains datasets whose log standard deviation falls below the pool mean plus one standard deviation.
Both calculations use population standard deviations. Constant scores have undefined log dispersion.
The large-scale score must exceed the baseline and match or exceed the small-scale score.
Missing comparison values yield an unknown decision.

##### Step 2. Run the pretraining comparison

```bash
python run.py
```

The default CPU run generates 160 unique random nucleotide strings of length 17, with 128 for training and 32 for validation.
Each string yields 16 overlapping pairs and one prediction target.
The three runs share initial weights, batch order, target positions and a fixed seed (7).
Each run performs 20 updates with a batch size of 16.

| Run | Objective and vocabulary |
| --- | --- |
| A | Hide the target and its overlapping neighbors. Score the target alone. |
| B | Add an equally weighted CSP loss on visible pairs through a separate prediction head. |
| C | Replace the most frequent training pair with a reserved token wherever visible and exclude that pair from prediction targets. Keep the embedding size fixed. |

To run both steps together, use `bash scripts/run.sh`.

### Method and Code

| Component | Implementation |
| --- | --- |
| Dataset selection criteria | [dataset/select.py](dataset/select.py) |
| Sequence generation and data splits | [dataset/data.py](dataset/data.py) |
| Neighbor masking | [guide/masking.py](guide/masking.py) |
| Complementary strand prediction | [guide/csp.py](guide/csp.py) |
| Overlapping pairs and token removal | [tokenizer/kmer.py](tokenizer/kmer.py) |
| Sequence encoder and training loop | [run.py](run.py) |

### Evaluation

Each run writes a comparison to `outputs/<timestamp>/summary.csv`.
Accuracy and coverage are fractions computed on validation targets retained across all three groups.
The summary also reports final-batch training losses and the number and fraction of visible training positions replaced.
The CSP loss applies to group B.

The bundled scores and generated sequences exercise the implementation. Reproducing the paper's performance tables requires the original experimental datasets and training configurations.

Run the tests with the following command.

```bash
python -m unittest discover -s tests -v
```
