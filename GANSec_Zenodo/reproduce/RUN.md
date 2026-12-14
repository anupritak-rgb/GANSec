# Reproducing every number in the manuscript

Seven experiments produce every figure in the paper. Each writes a CSV; `verify.py`
re-derives every reported value from those CSVs and fails loudly on any mismatch.

## Two environments, on purpose

The generative arms are sensitive to the numerical library build: identical seeds on a
different BLAS move generator arm means by up to 1.8 percentage points, while the
observed-data arms are bit-identical. Two environments are therefore pinned separately,
and **every paired contrast is computed within one of them** so that library differences
cancel inside each comparison.

| Environment | Pin file | Used by |
| --- | --- | --- |
| `primary` | `requirements-primary.txt` | experiments 1-5 and 7 |
| `ctgan` | `requirements-ctgan.txt` | experiment 6 only |

CTGAN pulls a newer torch and numpy, which is why it is isolated. Experiment 6 runs the
bootstrap and tuned-cGAN arms alongside CTGAN inside that environment, so Table 4 is
internally consistent.

## Inputs

| Input | Source | SHA-256 |
| --- | --- | --- |
| PhiUSIIL archive | `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip` | `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a` |
| Control corpus | Mendeley `doi:10.17632/c2gw7fy2j4` (copy fetched from the mirror in `fetch_inputs.sh`) | `21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c` |

`fetch_inputs.sh` downloads both and checks the digests. The PhiUSIIL digest is also
enforced inside `experiment.py`, which refuses to run on a different archive.

## Running

```shell
bash fetch_inputs.sh                     # downloads inputs, verifies digests
bash run_all.sh                          # builds both environments, runs 1-7
python verify.py --data out              # re-derives every reported number
```

Total runtime is about 25 minutes, dominated by experiment 6.

## The seven experiments

| # | Script | Environment | Output | Feeds |
| --- | --- | --- | --- | --- |
| 1 | `experiment.py` | primary | `scores.csv`, `diagnostics.csv` | Table 5, deposited primary run |
| 2 | `sensitivity.py` | primary | `repair_sensitivity.csv`, `paired_intervals.csv` | Section 7.6, Figure 3 |
| 3 | `summarise.py` | primary | `mean_scores.csv`, figures | Figures 2 and 3 |
| 4 | `shift.py --train-source all` | primary | `shift_scores_trainall.csv` | Tables 2 and 3 |
| 5 | `tune.py` | primary | `tuning_search.csv`, `tuned_final.csv` | Section 7.4 selection |
| 6 | `ctgan_arm.py` | ctgan | `ctgan_scores_perhalf.csv` | Table 4 |
| 7 | `allarms_recomputed.py` | primary | `allarms_recomputed.csv` | Section 7.1 recomputation |
| 7b | `recompute.py` | primary | `recompute_scores.csv` | Section 7.1 bootstrap-only check |
| 7c | `control_corpus.py` | primary | `control_corpus.csv` | Table 6 |

## What is not bit-reproducible

`shift.py --train-source A` and the headline interval of Figure 2 come from the deposited
primary run made under the authors' original Anaconda environment. Those values are
reported as such in the manuscript. Everything else regenerates from the scripts here.
