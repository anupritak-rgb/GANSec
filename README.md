# GANSec

**Conditional generative adversarial networks for phishing detection under scarce labels and a fixed false-alert budget**

Anuprita Korde, Ashwini Dalvi, Sagar Korde, Abhijeet Pasi and Irfan Siddavatam  
K J Somaiya School of Engineering, Mumbai, India

With 256 real phishing labels, boosted-tree recall on held-out domains was 87.9% with minority resampling and 82.2% with a plain conditional GAN. The paired difference was −5.6 percentage points (95% interval −6.8 to −4.6). The threshold for each fit was selected for a 1% false-positive budget on separate legitimate records. These results apply to the aggregate PhiUSIIL benchmark and the tested training budgets.

- [Read the 20-page manuscript](Zenedo-ready/Conditional_GANs_for_Phishing_Detection.pdf)
- [Edit the Word manuscript](Zenedo-ready/Conditional_GANs_for_Phishing_Detection.docx)
- [Reproduce the experiments and inspect the deposit package](Zenedo-ready/README.md)
- [Read the citation audit and corrections](Zenedo-ready/Citation_audit.md)
- [Inspect the results for each DOI](Zenedo-ready/references.csv)
- [Consult the updated article writing guide](Article_Writing_Guide.docx)
- [Open the blank journal template as supplied](Journal_of_Cyber_Security_Technology_Template.docx)

The target journal is the *Journal of Cyber Security Technology*. The Word manuscript was prepared in the supplied template. The research package is staged for author review. A public deposit and journal submission are separate from this project.

## Reuse

The three analysis scripts, `Zenedo-ready/experiment.py`, `Zenedo-ready/sensitivity.py` and `Zenedo-ready/summarise.py`, are released under the [MIT license](LICENSE-CODE). Each carries an `SPDX-License-Identifier: MIT` header. Everything else, including the manuscript, the results, the figures and the citation audit, is released under the [Creative Commons Attribution 4.0 International license](LICENSE).

Cite the work using [CITATION.cff](CITATION.cff). The deposit metadata records CC BY 4.0, because Zenodo accepts a single license field; the MIT terms for the three scripts are carried by `LICENSE-CODE` inside the package. The original PhiUSIIL records stay under UCI's own CC BY 4.0 notice and are not redistributed here; only derived aggregate results accompany the package.
