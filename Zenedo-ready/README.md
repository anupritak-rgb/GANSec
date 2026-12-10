# GANSec research package

**Conditional generative adversarial networks for phishing detection under scarce labels and a fixed false-alert budget**

Anuprita Korde (0009-0005-2650-1414), Ashwini Dalvi (0000-0001-9015-457X), Sagar Korde (0000-0002-6289-6741), Abhijeet Pasi (0009-0002-0841-573X) and Irfan Siddavatam (0000-0002-0858-3154). All five authors share the affiliation K J Somaiya School of Engineering, Mumbai, India.

## Read the results

The Word manuscript uses the supplied journal template. The PDF fixes the verified 20-page layout. At 256 phishing labels, bootstrap augmentation yielded 87.9% recall for boosted trees, compared with 82.2% for the plain cGAN. The paired cGAN-minus-bootstrap difference was −5.6 percentage points (95% interval −6.8 to −4.6). The moment model with full count repair reached 74.2% recall despite substantially better marginal fit. A separate repair analysis recovered 82.8% with bounds alone and 74.1% with rounding alone.

## Reproduce the study

Use Python 3.12 and run the commands below from this directory. The recorded run used Python 3.12.7 on Windows 11, an Intel Core i9-13900HX and CPU tensors. Each training process limits numerical libraries to one thread. The command reads aggregate features and a grouping key from a published static archive. It never opens a URL from a dataset row.

```shell
python -m pip install -r requirements.txt
python experiment.py --archive cache/phiusiil.zip --out reproduction
python sensitivity.py --archive cache/phiusiil.zip --out reproduction
python summarise.py --out reproduction
```

The experiment downloads the UCI archive on first use and checks its SHA-256 digest. To run offline, place the verified archive at the specified path. The source is PhiUSIIL by Arvind Prasad and Shalini Chandra, distributed through UCI. The original data carry UCI's CC BY 4.0 notice. Only derived aggregate results accompany this package. [Dataset record](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) · [Source paper](https://doi.org/10.1016/j.cose.2023.103545)

A fresh run on the recorded software stack reproduced all 256 primary score records and 64 diagnostic records exactly after excluding wall-clock time. A later run used the pinned package versions on a different numerical library build, pip wheels in place of the recorded Anaconda environment. It reproduced the input digest, the split and all 128 records of the four non-generative arms exactly. The generator-dependent records agreed less closely: 24 of 128 matched exactly, and single draws differed by as much as 20 percentage points of recall, because 350 adversarial updates amplify small differences in floating-point arithmetic. Arm means stayed within 1.8 percentage points, the largest shift being the repaired moment model under logistic regression at 64 labels. The mean Kolmogorov-Smirnov distance after repair moved from 0.085 to 0.082 and the paired cGAN difference at 256 labels moved from -5.6 to -5.1 percentage points. Of 112 pairwise comparisons between arms, three reversed, each between arms lying within about one point of each other: the plain against the moment generator under boosted trees at 256 labels, and the repaired moment model against class weights and against the bootstrap under logistic regression at 256 labels. The comparisons the manuscript draws its conclusions from held, namely resampling above every generator at both budgets, interpolation highest at 64 labels, the repaired moment model lowest at 256 labels, and repair reducing tree recall at both budgets. Expect bit-identical generator output only on the recorded stack. The repair analysis also asserts that its refits reproduce the boosted-tree recall values of the run it accompanies, to within 1e-12.

The three commands reconstruct the metrics, repair ablations, paired intervals and figures. Runtime measurements depend on hardware. The four non-generative arms should match exactly on any build. Compare generator-dependent columns as arm means rather than single draws if using a different operating system or numerical library build. Every result CSV is written with newline endings on every platform, so line endings are never the cause of a mismatch against the digests in `SHA256SUMS.txt`. Evaluation used one fixed domain split and eight paired draws. The protocol was committed locally before training. The seed-and-domain uncertainty analysis and repair-only ablations were added after seeing the primary results. They are exploratory.

## Files

| File | Contents |
| --- | --- |
| `PROTOCOL.md` | Design recorded before the primary experiment |
| `results/design.json` | Input digest, feature names, sample counts, seeds and software versions |
| `results/scores.csv` | 256 primary evaluations, one per seed, budget, detector and training arm |
| `results/diagnostics.csv` | Per-draw marginal distances, bound failures, fractional rows, distinctness and time |
| `results/repair_sensitivity.csv` | 144 boosted-tree evaluations for the post hoc decomposition |
| `results/paired_intervals.csv` | Six differences in recall against the matched bootstrap and two-way percentile intervals |
| `results/mean_scores.csv`, `results/mean_diagnostics.csv` | Unrounded means used in the manuscript |
| `results/paired_recall.png`, `results/repair_recall.png` | Figures 1 and 2 |
| [Citation audit](Citation_audit.md) | Results from six citation tools, disagreements and bibliography corrections |
| [Reference ledger](references.csv) | 35 DOIs in citation order, with the verification source and tool results for each entry |
| `zenodo-metadata.json` | Draft deposit metadata with the five creators, ORCIDs and the CC BY 4.0 license |
| `LICENSE` | Creative Commons Attribution 4.0 International legal code, for the manuscript, results and audit |
| `LICENSE-CODE` | MIT license, for `experiment.py`, `sensitivity.py` and `summarise.py` |
| `SHA256SUMS.txt` | Digests of the deposit files, excluding this manifest itself |

CSV recalls, false-positive rates and average precision are fractions. Multiply recall and false-positive rates by 100 for percentages. In the interval table, multiply differences by 100 for percentage points. A `+projection` arm applies rounding and then the length bounds. The sensitivity analysis isolates those operations. The calibration budget and the reference prevalence for AP are both 1% and have different meanings.

## Deposit status

The package is staged locally for author review. Confirm the corresponding author and the declarations before public deposit. The manuscript, results, figures and citation audit are released under the Creative Commons Attribution 4.0 International license in `LICENSE`. The three analysis scripts are released under the MIT license in `LICENSE-CODE` and carry `SPDX-License-Identifier: MIT` headers. The deposit metadata records `cc-by-4.0` because Zenodo accepts one license field. Confirm both choices and the publication date at release. Zenodo assigns the deposit DOI when it is reserved or published.
