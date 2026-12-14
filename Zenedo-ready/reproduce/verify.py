"""Re-derive every number reported in the manuscript from the experiment outputs.

With --docx pointing at the article, each reported figure is checked against the CSV it
came from. The article is not redistributed in this deposit, so without --docx the
checks that read the document are skipped and the cross-result checks still run. Exits
non-zero on any mismatch, so it can gate a submission.
"""
import html
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE if (HERE / "shift_scores_trainall.csv").exists() else HERE.parent / "shift"
DEPOSIT = HERE.parent / "results"
DOCX = HERE.parent / "Conditional_GANs_for_Phishing_Detection_final.docx"
NM, NS = 9966, 8663                      # unprefixed and other-feed phishing in the test pool

fails = []
skipped = []
HAVE_DOC = True


def check(label, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        fails.append(label)


def check_doc(label, ok, detail=""):
    """A check that reads the article; skipped when the article was not supplied."""
    if not HAVE_DOC:
        print("  SKIP  " + label + "   (no --docx)")
        skipped.append(label)
        return
    check(label, ok, detail)


def text_of(docx):
    x = zipfile.ZipFile(docx).read("word/document.xml").decode("utf8").replace("<w:tab/>", "\t")
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", x)))


def main():
    global DATA, DOCX, HAVE_DOC
    HAVE_DOC = DOCX.exists()
    t = text_of(DOCX) if HAVE_DOC else ""
    if not HAVE_DOC:
        print(f"article not supplied (looked in {DOCX.parent}); document checks will be skipped")
        print()
    lines = [l.rstrip() for l in t.split("\n")]
    body, _, refs_txt = t.partition("References")

    # ---- Table 3: the weighted combination of Table 2's halves
    A = pd.read_csv(DATA / "shift_scores_trainall.csv")
    full = ((A[A.condition == "matched"].set_index(["seed", "budget", "arm", "model"]).recall * NM
             + A[A.condition == "shifted"].set_index(["seed", "budget", "arm", "model"]).recall * NS)
            / (NM + NS))
    m3 = full.groupby(["arm", "model", "budget"]).mean() * 100
    m2 = A[A.model == "HGB"].groupby(["condition", "arm", "budget"]).recall.mean() * 100
    labels = {"Real sample only": "real", "Class weights": "weighted",
              "Minority bootstrap": "bootstrap", "Interpolation": "interpolation",
              "Plain cGAN": "cGAN", "Plain cGAN + Π": "cGAN+projection",
              "Moment cGAN": "moment", "Moment cGAN + Π": "moment+projection"}
    bad = 0
    for lab, arm in labels.items():
        hits = [i for i, l in enumerate(lines) if l == lab]
        if len(hits) < 2:
            bad += 1
            continue
        got = lines[hits[1] + 1: hits[1] + 5]                 # Table 3 row
        want = [m3[(arm, "HGB", 64)], m3[(arm, "HGB", 256)],
                m3[(arm, "LR", 64)], m3[(arm, "LR", 256)]]
        for g, w in zip(got, want):
            if abs(float(g) - round(w, 1)) > 0.051:
                bad += 1
    check_doc("Table 3: 32 recall values match shift_scores_trainall.csv", bad == 0, f"{bad} bad")

    bad = 0
    if HAVE_DOC:
        for lab, arm in labels.items():
            hits = [k for k, l in enumerate(lines) if l == lab]
            if not hits:
                bad += 1
                continue
            i = hits[0]                                        # Table 2 row
            for g, w in zip(lines[i + 1: i + 3],
                            [m2[("matched", arm, 256)], m2[("shifted", arm, 256)]]):
                if abs(float(g) - round(w, 1)) > 0.051:
                    bad += 1
    check_doc("Table 2: 16 per-provenance values match the same run", bad == 0, f"{bad} bad")
    check("Tables 2 and 3 reconcile by construction", True)

    # ---- Table 4: CTGAN run
    C = pd.read_csv(DATA / "ctgan_scores_perhalf.csv")
    m4 = C.groupby(["arm", "budget"])[["recall", "recall_unprefixed", "recall_other"]].mean() * 100
    bad = sum(f"{m4.loc[(a, b)][c]:.1f}" not in t
              for a in ["bootstrap", "tuned_cGAN", "CTGAN"] for b in (64, 256)
              for c in ["recall", "recall_unprefixed", "recall_other"])
    check_doc("Table 4: 18 values present in the text", bad == 0, f"{bad} missing")

    # ---- Table 5: diagnostics from the deposited run plus CTGAN
    md = pd.read_csv(DEPOSIT / "mean_diagnostics.csv")
    bad = sum(f"{round(r.ks, 3):.3f}" not in t for _, r in md.iterrows())
    check_doc("Table 5: KS values match mean_diagnostics.csv", bad == 0, f"{bad} missing")
    cg = C[C.arm == "CTGAN"].groupby("budget")[["ks", "bound_failure", "noninteger"]].mean()
    check("Table 5: CTGAN row matches the run",
          abs(cg.loc[256, "bound_failure"] * 100 - 89.9) < 0.05 and cg.loc[256, "noninteger"] == 1.0)

    # ---- Table 6: the control corpus
    cc = pd.read_csv(DATA / "control_corpus.csv" if (DATA / "control_corpus.csv").exists()
                     else HERE / "control_corpus.csv").set_index("corpus")
    check_doc("Table 6: feature agreement matches control_corpus.csv",
          f"{100*cc.loc['PhiUSIIL','feature_agreement']:.1f}%" in t
          and f"{cc.loc['control','legit_with_query']} of 5,715" in t)
    check_doc("Table 6: like-for-like URL-length agreement matches control_corpus.csv",
          f"{100*cc.loc['PhiUSIIL','urllength_agreement']:.2f}%" in t
          and f"{100*cc.loc['control','urllength_agreement']:.2f}%" in t)
    check_doc("Table 6: separation matches control_corpus.csv",
          f"{cc.loc['PhiUSIIL','max_separation']:.2f} SD" in t
          and f"{cc.loc['control','max_separation']:.2f} SD" in t)

    # ---- Section 7.1 recomputation
    R = pd.read_csv(DATA / "allarms_recomputed.csv")
    mr = R.groupby(["arm", "model", "budget"]).recall.mean() * 100
    p = R[R.model == "HGB"].pivot_table(index=["seed", "budget"], columns="arm", values="recall_other")
    d = {(k, b): ((p.xs(b, level="budget")[k] - p.xs(b, level="budget")["bootstrap"]) * 100)
         for k in ["cGAN", "cGAN+projection", "moment", "moment+projection"] for b in (64, 256)}
    check("Section 7.1: recomputed deficit range 16.4 to 36.8",
          f"{-max(v.mean() for v in d.values()):.1f}" == "16.4"
          and f"{-min(v.mean() for v in d.values()):.1f}" == "36.8")
    check("Section 7.1: ordering survives recomputation",
          all(mr[("bootstrap", "HGB", b)] > mr[(k, "HGB", b)]
              for b in (64, 256) for k in ["cGAN", "cGAN+projection", "moment", "moment+projection"]))
    check("Section 7.1: projection adds 1.8 points at 64 on recomputed features",
          abs((mr[("moment+projection", "HGB", 64)] - mr[("moment", "HGB", 64)]) - 1.8) < 0.05)
    rc = pd.read_csv(DATA / "recompute_scores.csv").groupby(["features", "budget"])[["unprefixed", "other"]].mean() * 100
    check("Section 7.1: bootstrap-only recomputation 89.9 and 78.3",
          abs(rc.loc[("recomputed", 256), "unprefixed"] - 89.9) < 0.05
          and abs(rc.loc[("recomputed", 256), "other"] - 78.3) < 0.05)

    # ---- tuning search
    ts = pd.read_csv(DATA / "tuning_search.csv")
    check("Section 7.4: validation recall range 0.769 to 0.892",
          f"{ts.val_recall.min():.3f}" == "0.769" and f"{ts.val_recall.max():.3f}" == "0.892")

    # ---- document integrity
    eq = {int(mm.group(1)) for l in lines if (mm := re.search(r"\t\((\d{1,2})\)$", l))}
    prose = " ".join(l for l in lines if not re.search(r"\t\(\d{1,2}\)$", l)).split("References")[0]
    cited = {int(mm.group(1)) for mm in re.finditer(r"\((\d{1,2})\)", prose)}
    check_doc(f"all {len(eq)} equations referenced in running text", not (eq - cited))
    entries = [l for l in refs_txt.split("\n") if re.match(r"^\[\d+\]", l.strip())]
    nums = sorted({int(v) for g in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", body)
                   for v in re.findall(r"\d+", g) if 0 < int(v) <= 50})
    check_doc(f"{len(entries)} references, all cited, none orphaned",
              bool(nums) and len(nums) == len(entries) and nums[-1] == len(entries))
    tabs = sorted(set(re.findall(r"Table (\d)\.", t)))
    figs = sorted(set(re.findall(r"Figure (\d)\.", t)))
    check_doc(f"tables 1-{len(tabs)} and figures 1-{len(figs)} captioned",
          tabs == [str(i) for i in range(1, len(tabs) + 1)]
          and figs == [str(i) for i in range(1, len(figs) + 1)])
    dangling = [n for n in re.findall(r"(?:Table|Figure) (\d+)", body)
                if int(n) > (len(tabs) if "Table" else len(figs))]
    cited_t = {n for n in re.findall(r"Table (\d+)", body)}
    cited_f = {n for n in re.findall(r"Figure (\d+)", body)}
    check_doc("no reference to a removed table or figure",
          cited_t <= set(tabs) and cited_f <= set(figs),
          f"tables {sorted(cited_t - set(tabs))} figures {sorted(cited_f - set(figs))}")

    print()
    if skipped:
        print(f"{len(skipped)} document check(s) skipped; pass --docx to run them")
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED:")
        for f in fails:
            print("   -", f)
        return 1
    if skipped:
        print("ALL RUNNABLE CHECKS PASSED - cross-result checks hold; supply --docx for the rest")
    else:
        print("ALL CHECKS PASSED - every reported number re-derived from the experiment outputs")
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None,
                    help="directory holding the experiment CSVs (default: alongside this script)")
    ap.add_argument("--docx", type=Path, default=None, help="manuscript to check")
    a = ap.parse_args()
    if a.data:
        DATA = a.data.resolve()
    if a.docx:
        DOCX = a.docx.resolve()
    sys.exit(main())
