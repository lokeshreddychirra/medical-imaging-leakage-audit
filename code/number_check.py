"""Recompute the numbers of the literature, brain tumour, end-to-end and Hugging Face parts from result files and find them in the text.

Each check gives a sentence fragment with the recomputed values filled in; it must occur in manuscript/manuscript_src.md.
Run: python -I -X utf8 code/number_check.py
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FT, TAB, PROC = ROOT / "results" / "finetune", ROOT / "results" / "tables", ROOT / "data" / "processed"
text = (ROOT / "manuscript" / "manuscript_src.md").read_text(encoding="utf-8")
bad = n = 0


def has(s):
    global bad, n
    n += 1
    if s not in text:
        bad += 1
        print("NOT FOUND:", s)


m = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "manifest.csv", dtype=str, keep_default_na=False)
g = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "groups.csv", dtype={"item_id": str}).group_clean
tr, te = m.split == "train", m.split == "test"
m["linked"] = g.isin(g[tr]).values
odd = (m.label == "glioma") & ~((m.width == "512") & (m.height == "512"))
assert not (odd & tr).any()
has(f"All {int((tr & (m.label == 'glioma')).sum()):,} gliomas in the training split are 512 by 512 pixels, whereas {int(odd.sum())} of the {int((te & (m.label == 'glioma')).sum())} gliomas")
un = int((te & ~m.linked).sum())
uo = int((odd & ~m.linked).sum())
assert uo == 70
has(f"half of the {un} unlinked images")
assert .47 < uo / un < .53
ph = int(m[te].phash.isin(m[tr].phash).sum())
has(f"no test file has an identical training file, but {ph} test images ({100 * ph / te.sum():.1f}%) have a training image with the same perceptual hash, and {len(m) - m.sha256.nunique()} files in the set")
assert not m[te].sha256.isin(m[tr].sha256).any()
has(f"{100 * m[te].linked.mean():.1f}% of its test images still have a linked training image")
has(f"from {int(odd.sum())} of {int(te.sum()):,} images to {uo} of {un} under our links")


# patient tracing, linked share, simple classifiers on the official test, public models by subset, grouping rules
P = json.loads((ROOT / "results" / "near_dups" / "patient_links_effect.json").read_text(encoding="utf-8"))
assert P["official_test_linked"] == int(m[te].linked.sum()) and P["traced_patients"] == P["figshare_patients"] == 233
has(f"we traced {P['traced_images']:,} of its {P['tumour_images']:,} tumour images to all {P['figshare_patients']} figshare patients; labels agreed for {P['label_agreement_pct']}%")
has(f"identical perceptual hashes alone found only {P['traced_by_identical_hash']:,} of them. Of the {P['official_test_traced']} traced images in the official test split, {P['official_test_traced_patient_in_train']} had")
has(f"{P['tumour_images'] - P['traced_images']} of the {P['tumour_images']:,} tumour images and all {P['no_tumour_images']:,} images without tumour could not be traced")
pl = P["official_test_linked_by_picture"]
has(f"In the Kaggle brain tumour MRI set, {100 * m[te].linked.mean():.1f}% of the {int(te.sum()):,} official test images had a copy or a same-patient image in the official training set ({pl:,} of them, {100 * pl / te.sum():.0f}%, by picture links alone)")
has(f"reproduces the {100 * m[te].linked.mean():.1f}% leaked share")
assert abs(ph / m[te].linked.sum() - .25) < .01  # "a quarter of the leaked brain tumour test images"
w = pd.read_csv(TAB / "table2_retest_wide.csv").set_index(["dataset", "model"])
K = lambda k, v: w.loc[("brain_nickparvar_kaggle", k), v]
has(f"lowered the 1-nearest-neighbour accuracy from {K('1nn', 'official')}% to {K('1nn', 'official_dedup')}%, and the linear classifier's from {K('linear', 'official')}% to {K('linear', 'official_dedup')}%")
has(f"{K('1nn', 'drop_random_to_clean')} points on the Kaggle brain tumour set")
H = pd.read_csv(ROOT / "results" / "hf_eval" / "clean_subset.csv")
H = H[(H.dataset == "brain_nickparvar_kaggle") & (H.eval_set == "official_test")].pivot(index="model", columns="subset", values=["acc", "bal_acc", "n"])
order = H["acc"]["all"].sort_values(ascending=False).index
top, h = H.loc[order[:4]], lambda c, x: f"{100 * top[c][x].min():.1f}% to {100 * top[c][x].max():.1f}%"
subs = [x for x in H["acc"].columns if x != "all"]
lk = max(subs, key=lambda x: H["n"][x].max())
nl = min(subs, key=lambda x: H["n"][x].max())
has(f"scored {h('acc', 'all')} overall: {h('acc', lk)} on the {int(top['n'][lk].iloc[0]):,} test images")
has(f"and {h('acc', nl)} on the other {int(top['n'][nl].iloc[0])} (balanced accuracy {h('bal_acc', lk)} against {h('bal_acc', nl)}). A fifth model fell from {100 * H['acc'][lk][order[4]]:.1f}% to {100 * H['acc'][nl][order[4]]:.1f}%")
R = pd.read_csv(FT / "source_size_by_rule.csv")
R = R[~R.model.str.startswith("Our")]
rr = lambda q, v: f"{R[R.rule == q][v].min():.1f}% to {R[R.rule == q][v].max():.1f}%"
nq = lambda q: int(R[R.rule == q].n_unlinked.iloc[0])
has(f"scored {rr('hash_patient', 'acc_linked')} on the {int(te.sum()) - nq('hash_patient'):,} leaked images and {rr('hash_patient', 'acc_unlinked')} on the other {nq('hash_patient')}; with the stricter cut-off, {rr('stricter', 'acc_unlinked')} on {nq('stricter')} clean images")
x = R[R.rule.isin(["hash_patient", "stricter", "main"])].acc_unlinked_without_odd
has(f"without them, the models scored {x.min():.1f}% to {x.max():.1f}% on the clean images")

# literature
L = json.loads((ROOT / "results" / "literature" / "trends_summary.json").read_text(encoding="utf-8"))
U, V = L["model_output_uncorrected"], L["without_pooled"]
has(f"Of {L['papers_using_a_dataset']} PubMed papers on ten popular datasets, {L['pct_patient_split']}% stated a patient-level split; in the {L['papers_with_accuracy']} reporting a test accuracy, the median was {L['median_acc']}% and {L['pct_ge99']}% reported 99% or more")
has(f"We found {L['papers_using_a_dataset']} PubMed papers that used one of these datasets for a deep-learning model; {L['papers_with_accuracy']} reported a test accuracy")
has(f"The median was {L['median_acc']}%, and {L['pct_ge99']}% of papers reported 99% or more")
has(f"P = {L['trend_ge99_cochran_armitage']['p']:.2f}; Fig. 2c")
has(f"Only {L['pct_patient_split']}% of the {L['papers_using_a_dataset']} papers stated that the split was made by patient or lesion, and {L['pct_external']}% tested on data from another source")
has("{} of {} and {} of {} reported 99% or more; these groups".format(*L["patient_split_with_acc"], *L["external_with_acc"]))
has(f"the same median and {U['pct_ge99']}% of {U['papers_with_accuracy']} papers at 99% or more")
assert U["median_acc"] == L["median_acc"]
has(f"gave {V['pct_ge99']}% of {V['papers_with_accuracy']} papers")
b = pd.read_csv(ROOT / "results" / "literature" / "by_publisher.csv").head(4)
has(f"from {b.pct_ge99.min():.1f}% ({b.publisher[b.pct_ge99.idxmin()]}) to {b.pct_ge99.max():.1f}% ({b.publisher[b.pct_ge99.idxmax()]})")
b = pd.read_csv(ROOT / "results" / "literature" / "by_dataset.csv")
has(f"ranged from {b.pct_ge99.min():.0f}% (APTOS) to {b.pct_ge99.max():.0f}% (LC25000)")
b = pd.read_csv(ROOT / "results" / "literature" / "trends_by_year.csv")
b = b[b.year.between(2021, 2026)]
has(f"between {b.pct_ge99.min():.1f}% and {b.pct_ge99.max():.1f}% of papers in each year from 2021 to 2026")
Q = pd.read_csv(ROOT / "results" / "literature" / "corrections_2026-12-22.csv", dtype=str)
has(f"{len(Q)} values in {len(Q.drop_duplicates(['dataset', 'pmid']))} records were changed or marked, and {Q[Q.field == 'exclude'].pmid.nunique()} retracted or withdrawn papers were excluded")

c = pd.read_csv(PROC / "brain_figshare_cheng" / "manifest.csv", dtype=str, keep_default_na=False)
sz = (c.width + "x" + c.height).value_counts()
has(f"{sz['512x512']:,} of the {len(c):,} figshare images are 512 by 512") if "figshare images are 512 by 512" in text else None

# end-to-end table and gaps
t = pd.read_csv(TAB / "tableS3_finetune.csv").set_index(["run", "test_images", "model"])
G = json.loads((TAB / "tableS3_gaps.json").read_text(encoding="utf-8"))
A = lambda r, p, k: f"{t.loc[(r, p, k), 'acc']:.1f}"
d = lambda k, v="acc": f"{G[k][v]:.1f}"
k = "finetuned:random_minus_clean"
has(f"On the Kaggle set it scored {A('random_s0', 'all', 'finetuned')}% under the random split and {A('clean_s0', 'all', 'finetuned')}% under the leak-free split (difference {d(k)} points, 95% CI {d(k, 'lo')} to {d(k, 'hi')}); on the same images the linear classifier lost {d('linear:random_minus_clean')} points and the 1-nearest-neighbour classifier {d('1nn:random_minus_clean')}")
k = "finetuned:figshare_random_minus_clean"
has(f"it scored {A('figshare_random_s0', 'all', 'finetuned')}% and {A('figshare_clean_s0', 'all', 'finetuned')}% (difference {d(k)} points, 95% CI {d(k, 'lo')} to {d(k, 'hi')}), against losses of {d('linear:figshare_random_minus_clean')} and {d('1nn:figshare_random_minus_clean')} points")
f = pd.read_csv(FT / "figshare_clean_s0_preds.csv")
f2 = pd.read_csv(FT / "clean_s0_preds.csv")
has(f"the leak-free test sets hold only {f2.group.nunique()} and {f.group.nunique()} independent groups")
z1 = P["first_leak_free_split"]
has(f"{z1['with_patient_in_training']:,} of its {z1['test_images']:,} test images still shared a patient with training. The network trained on it scored {z1['network_acc']:.1f}%")
has(f"gave the same picture ({t.loc[('random_s0', 'all', 'finetuned'), 'bacc']:.1f}% and {t.loc[('clean_s0', 'all', 'finetuned'), 'bacc']:.1f}%)")
has(f"the same recipe gave the {A('clean_s0', 'all', 'finetuned')}% above")
has(f"lost only {G['finetuned:random_minus_clean']['acc']:.1f} points when leaks were removed by re-splitting")
has(f"lost {G['finetuned:random_minus_clean']['acc']:.1f} and {G['finetuned:figshare_random_minus_clean']['acc']:.1f} points, with wide intervals")
has(f"which reach {G['finetuned:random_minus_clean']['hi']:.1f} and {G['finetuned:figshare_random_minus_clean']['hi']:.1f} points")
r1, rn, c1, cn = A("random_s0", "all", "1nn"), A("random_s0", "all", "finetuned"), A("clean_s0", "all", "1nn"), A("clean_s0", "all", "finetuned")
has(f"looked alike ({r1}% and {rn}%); under a leak-free split they did not ({c1}% and {cn}%)")
has(f"the memorising classifier ({r1}%) looked as good as the network ({rn}%), but without leaks it was {float(cn) - float(c1):.0f} points behind ({c1}% against {cn}%)")
has(f"the network scored {A('official', 'leaked', 'finetuned')}% on the linked images and {A('official', 'not leaked', 'finetuned')}% on the others, a gap of {d('finetuned:official_leaked_minus_not')} points")
o = pd.read_csv(FT / "official_preds.csv", dtype={"item_id": str}).set_index("item_id").reindex(m.item_id[te])
ok, uodd, unl = (o.pred == o.label).values, (odd & ~m.linked)[te].values, (~m.linked)[te].values
has(f"Of its {int((~ok & unl).sum())} errors on the unlinked images, {int((~ok & uodd).sum())} were on the {uo} gliomas from another source; on the other {int((unl & ~uodd).sum())} images it scored {100 * ok[unl & ~uodd].mean():.1f}%")
D = pd.read_csv(FT / "difficulty_control.csv")
D = D[D.setting.str.contains("5-fold")].set_index(["model", "official_test_images"]).acc
has(f"the linear classifier still scored {D['linear', 'linked']:.1f}% on the linked official images and {D['linear', 'not linked']:.1f}% on the others, and the 1-nearest-neighbour classifier {D['1nn', 'linked']:.1f}% and {D['1nn', 'not linked']:.1f}%")
S = pd.read_csv(FT / "source_size_simple.csv").set_index(["run", "model", "part"])
v = lambda r, k, p: f"{S.loc[(r, k, p), 'acc']:.1f}"
q, w = "not linked, odd-sized gliomas", "not linked, without odd-sized gliomas"
has(f"the two classifiers got {v('official', '1nn', q)}% and {v('official', 'linear', q)}% of them right; on the other {int(S.loc[('official', '1nn', w), 'n'])} images they scored {v('official', '1nn', w)}% and {v('official', 'linear', w)}%")
z = [S.loc[(r, "network", "odd-sized gliomas")] for r in ("random_s0", "clean_s0")]
nt = [int(odd.sum() - x.n) for x in z]
has(f"so that {nt[0]} or {nt[1]} of them were in training, the network we trained ourselves (see above) got {z[0].n * z[0].acc / 100:.0f} of {int(z[0].n)} and {z[1].n * z[1].acc / 100:.0f} of {int(z[1].n)}")

# sources
J = json.loads((FT / "sartaj_summary.json").read_text(encoding="utf-8"))
assert J["odd_in_sartaj_test_glioma_folder"] == J["odd_gliomas"] == J["odd_same_file"] == 76
has(f"all {J['odd_gliomas']} odd-sized gliomas are byte-identical to images in the test glioma folder of the SARTAJ set")
has(f"{J['sartaj_train_gliomas_from_figshare_le2']} of its {J['sartaj_train_gliomas']} training gliomas are copies of figshare images, against {J['sartaj_test_gliomas_from_figshare_le2']} of its {J['sartaj_test_gliomas']} test gliomas")
words = {5: "five", 6: "six"}
has(f"At least {words[J['odd_same_scan_other_label']]} of the {J['odd_gliomas']}, all among the {words[int((odd & m.linked).sum())]} with a linked training image")
has(f"({words[J['odd_label_conflict_candidates']]} pairs; {words[J['odd_same_scan_other_label']]} showed the same scan")
has(f"how many of the other {J['odd_gliomas'] - J['odd_same_scan_other_label']} are wrong")
B = pd.read_csv(FT / "source_by_class.csv")
B = B[(B.traced == "SARTAJ") & (B.model != "our network")]
rng = lambda lab: (B[B.label == lab].acc.min(), B[B.label == lab].acc.max())
fm = lambda x: f"{x:.1f}".replace("100.0", "100")
(a1, a2), (b1, b2), (c1, c2) = rng("meningioma"), rng("notumor"), rng("glioma")
assert set(B[B.label == "glioma"].n) == {76} and B.model.nunique() == 4
has(f"scored {fm(a1)}% to {fm(a2)}% on the SARTAJ meningiomas and {fm(b1)}% to {fm(b2)}% on its images without tumour, but {fm(c1)}% to {fm(c2)}% on its 76 gliomas")
has(f"scored about 95% overall but {c1:.0f}% to {c2:.0f}% on 76 gliomas")
assert 100 - c2 > 80
W = pd.read_csv(FT / "source_size_summary.csv")
W.columns = ["model", "part", "n", "acc", "lo", "hi"][: len(W.columns)]
W = W[~W.model.str.startswith("Our")]
x = W[W.part == "not linked, odd-sized gliomas"].acc
y = W[W.part == "not linked, without the odd-sized gliomas"].acc
has(f"The four working models got {x.min():.1f}% to {x.max():.1f}% of them right")
has(f"on the other {un - uo} unlinked images the same models scored {y.min():.1f}% to {y.max():.1f}%".replace("on the", "On the", 1))

# accuracy claims against 95% intervals on the official test (all images, then images with no linked training image)
C, T = pd.read_csv(ROOT / "results" / "hf_eval" / "clean_subset.csv"), pd.read_csv(TAB / "table3_hf_models.csv")
C = C[C.eval_set.isin(["official_test", "isic2018_test"])].set_index(["model", "subset"])
res = {}
for sub in ("all", "clean"):
    k = {"above": 0, "inside": 0, "below": 0}
    for _, r in T[T.claimed_accuracy.notna()].iterrows():
        if (r.model, sub) in C.index:
            lo, hi = (round(100 * C.loc[(r.model, sub), x], 1) for x in ("ci_lo", "ci_hi"))  # one decimal, as the claims
            k["above" if r.claimed_accuracy > hi else "below" if r.claimed_accuracy < lo else "inside"] += 1
    res[sub] = k
has(f"Across the {sum(res['all'].values())} models that stated an accuracy")
has(f"for {res['all']['above']} (brain tumour 4 of 4")
has(f"inside the interval for {res['all']['inside']} and below it for {res['all']['below']}")
has(f"it was above for {res['clean']['above']}, inside for {res['clean']['inside']} and below for {res['clean']['below']}")
has(f"Of {sum(res['all'].values())} accuracy claims for Hugging Face models, {res['all']['above']} were above")
# abstract: contradictory labels among the odd-sized test gliomas
L = pd.read_csv(ROOT / "results" / "finetune" / "odd_glioma_label_conflicts.csv")
k = int(L.same_scan_by_eye.astype(str).str.lower().isin(["true", "yes", "1"]).sum())
has(f"at least { {5: 'five'}.get(k, k) } with contradictory labels")
print(f"{n} statements checked, {bad} not found")
