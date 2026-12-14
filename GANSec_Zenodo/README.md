# Reproducibility package

Code, pinned environments and per-draw results for a study of the PhiUSIIL phishing
URL benchmark and of minority augmentation at a calibrated false-alert budget.

**The article itself is not included in this deposit, by the authors' decision.** Cite
the published version; this package reproduces its numbers.

## What is here

| Path | Contents |
| --- | --- |
| `reproduce/` | Every experiment, both pinned environments, and `verify.py` |
| `reproduce/RUN.md` | How to run all seven experiments from scratch |
| `results/` | The authors' original primary run, referenced as the deposited run |
| `references.csv`, `Citation_audit.md` | The bibliography and its verification record |
| `PROTOCOL.md` | The pre-registered analysis protocol |
| `LICENSE`, `LICENSE-CODE` | CC BY 4.0 for data and text, MIT for the scripts |

## Reproducing

```shell
cd reproduce
bash fetch_inputs.sh          # both corpora, digest-checked
bash run_all.sh               # both environments, all seven experiments (~25 min)
python verify.py --data out   # re-derives every reported number
```

`verify.py` also accepts `--docx` pointing at the published article, which turns on the
checks that compare the article's text against these result files. Without it, the
cross-result checks still run: that the provenance halves recombine to the full-pool
recalls, that the CTGAN validity figures match its run, that the ordering survives
recomputing the coordinates, and that the tuning search covers the reported range.

## What reproduces exactly, and what does not

Observed-data arms are bit-identical across machines. Generative arms are sensitive to
the numerical library build: identical seeds on a different BLAS move generator arm
means by up to 1.8 percentage points, while every qualitative conclusion holds. Two
environments are pinned separately for this reason, and every paired contrast is
computed inside one of them so library differences cancel within each comparison.

`results/` and the values it feeds come from the authors' original Anaconda environment
and are reported as such; everything else regenerates from the scripts here.

## Inputs

| Input | Source | SHA-256 |
| --- | --- | --- |
| PhiUSIIL | UCI dataset 967 | `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a` |
| Control corpus | Mendeley `doi:10.17632/c2gw7fy2j4.3`, CC BY 4.0 | `21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c` |

Neither corpus is redistributed here. `fetch_inputs.sh` downloads both and refuses to
continue if either digest differs from the value above.
