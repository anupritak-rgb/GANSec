# Citation audit

Checked on 5 December 2026 against the Word manuscript in the journal template. All 35 bibliography entries have distinct registered DOIs. Their titles and cited surnames, in author order, agree with the registration records after normalising typography. Crossref registered 32 records and DataCite registered the three arXiv preprints. All 35 works were first published in 2023 or later. Five appeared in the *Journal of Cyber Security Technology*.

The first appearances of the citations run from 1 through 35. Each of the 39 in-text citation groups resolves to a bibliography entry, and numbers within groups are in ascending order. Six passages now place the relevant citation immediately after the method, dataset or application it supports. The reference numbers already followed first appearance.

## Results by tool

| Tool and version checked | Input and method | Result |
| --- | --- | --- |
| [RefChecker](https://github.com/markrussinovich/refchecker/tree/684f9b3) (`markrussinovich/refchecker`) | CLI applied to the final Word bibliography transcribed to BibTeX | 35 checked, zero errors, zero unverified. One venue warning at [3] arose from the HTML encoding of the ampersand in *Computers & Security*. |
| [HalluCiteChecker](https://github.com/yusuke1997/HalluCiteChecker/tree/aaed69e) | Fuzzy title matcher, threshold 90, with a local corpus of the 35 titles retrieved from the DOI registries | 35 titles matched. The separate row-by-row check also confirmed each title against its own DOI. |
| [PaperAnalysisUtility](https://github.com/DiePaupi/PaperAnalysisUtility/tree/7784f4a) | Numeric citation parser applied to the Word paragraphs up to the reference list | 39 citation groups, 35 distinct entries cited, zero unresolved groups. |
| [References-Validation / CheckIfExist](https://zabbonat.github.io/References-Validation/) ([source](https://github.com/zabbonat/References-Validation/tree/c708ed9)) | Fallback resolver given the DOI, cited fields and literal Word entry | 35 exact DOI matches. Crossref supplied 31, arXiv three and OpenAlex one. |
| [Hallucinator](https://github.com/gianlucasb/hallucinator) 0.2.2 | Python validator supplied with the cited title, surnames and DOI | 29 verified, five mismatches and one lookup miss. The six flagged entries are documented below. |
| [CiteVerifier](https://github.com/NKU-AOSP-Lab/CiteVerifier/tree/58f58d7) | DBLP title matcher, minimum similarity 0.90. An official DBLP query for DOI variants and exact titles supplied 26 candidate publication records. | 21 title matches. Fourteen entries had no match in the retrieved records. A title match can refer to another edition of a work. |

Several tools query the same metadata providers. The RefChecker row refers to `markrussinovich/refchecker`, the bibliography checker linked above, and not to the similarly named `amazon-science/RefChecker`, which detects hallucinations in generated text. The citation ledger records the raw status from each tool beside the DOI, registry and OpenAlex record so readers can trace disagreements. The checks cover bibliographic identity and citation order. Interpretation of the sources is an editorial judgment. [Reference-level results](references.csv)

## Bibliography corrections

| Entry | Correction | Evidence |
| --- | --- | --- |
| [7] Kaitholikkal Sasi and Balakrishnan | Completed the page range, 2165–2172. | [Publisher PDF](https://ijai.iaescore.com/index.php/IJAI/article/download/23675/14020) |
| [11] Zhou | Changed the year accompanying volume 10, issue 1 to 2026. The article first appeared online in 2025. | [Publisher record](https://www.tandfonline.com/doi/full/10.1080/23742917.2025.2492923) |
| [31] Lautrup and colleagues | Added ACM article number 90. The locator now identifies pages 90:1–90:38. | [Published article](https://portal.findresearcher.sdu.dk/files/279240817/3704437.pdf) and [DBLP record](https://dblp.org/rec/journals/csur/LautrupHZS25.html) |

Two ledger dates also changed. Reference [3] first appeared online in 2023 and was assigned to a 2024 volume. Reference [12] first appeared online in 2025 and was assigned to a 2026 issue. The ledger preserves both the first-publication year and the year cited with the volume or issue. [Reference 3 record](https://openalex.org/W4387826905) and [reference 12 publisher record](https://ieeexplore.ieee.org/document/11230632)

## Review of Hallucinator flags

For each entry below, the DOI registration matched the cited title and surnames, including their order. The DOI-specific OpenAlex record also matched the title, and CheckIfExist returned the cited DOI. Reference [4] has a publisher correction linked from Crossref. The manuscript cites this work for its use of hybrid sampling. The notice is recorded in the audit alongside the original article.

| Entry | Tool result | Record used to resolve the flag |
| --- | --- | --- |
| [4] Srivastava and Sharan, phishing website classification | Mismatch | [Article](https://doi.org/10.1080/23742917.2023.2240606) and [publisher correction](https://doi.org/10.1080/23742917.2023.2256118) |
| [6] L and Emilin Shyni, GAN-based phishing detection | Mismatch | [IEEE proceedings article](https://doi.org/10.1109/ICPCSN62568.2024.00010) |
| [9] Kapoor and Narayanan, leakage in machine learning | Lookup miss | [Patterns article](https://doi.org/10.1016/j.patter.2023.100804) and [DBLP record](https://dblp.org/rec/journals/patterns/KapoorN23) |
| [15] Glazyrina and colleagues, phishing detection under distribution shifts | Mismatch | [Technologies article](https://doi.org/10.3390/technologies14110766) |
| [34] Cormode and colleagues, synthetic tabular data | Mismatch | [ACM proceedings article](https://doi.org/10.1145/3711896.3736562) |
| [35] Decruyenaere and colleagues, debiasing synthetic data | Mismatch | [NeurIPS proceedings article](https://doi.org/10.52202/079017-1315) |
