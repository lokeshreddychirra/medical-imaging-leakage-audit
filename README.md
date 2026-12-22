# Clean splits and a leakage checker for ten public medical imaging datasets

Companion files for the paper "The 99% problem: leaked test images, disputed labels and unchecked public models in ten medical imaging datasets" by Lokesh Reddy Chirra (Independent Researcher, Peachtree City, Georgia, USA) and Srikanth Reddy Maddika, MD (WellStar Spalding Regional Hospital, Griffin, Georgia, USA). The preprint link and DOI will be added here.

Many papers on these ten datasets report 99% test accuracy or more. In most of the datasets, test images have copies, mirrored copies, near-identical neighbouring slices or same-patient images in the training data. This package gives, for every image, a "clean group" that keeps those images together, and a ready-made group-level split, so that a test set can be built that shares no group with training. It also includes a script to check any train/test split for leaks.

No images are included. Download the images from their original sources (below) and use the file names and SHA-256 hashes here to match them.

## Contents

| Path | What it holds |
|---|---|
| `splits/<dataset>.csv` | One row per image (columns below) |
| `lists/kermany_in_covid_radiography.csv` | 2,684 images in the COVID-19 Radiography Database that are Kermany paediatric chest X-rays (pHash Hamming distance 2 or less) |
| `lists/cheng_patients_in_nickparvar.csv` | 4,846 Kaggle brain tumour MRI images traced to the 233 patients of the figshare (Cheng) dataset, with the matching figshare image and the pixel correlation of the match |
| `literature/papers.csv` | One row per dataset and paper (PubMed ID): test accuracy, split level and external test as stated in the abstract, after correction. The last column marks accuracies given for several datasets together or for a dataset the abstract does not name |
| `literature/corrections.csv` | Every value changed or marked after the language model's extraction, with the reason; `exclude` marks retracted or withdrawn papers |
| `literature/check_sample.csv` | The 100 records read in full by a second language model to measure errors, before and after correction. No human reader's answers are included |
| `models/` | Claimed and measured accuracy of the Hugging Face models, accuracy by image subset with 95% intervals, and the audit of their model cards |
| `lists/odd_sized_test_gliomas_in_nickparvar.csv` | The 76 gliomas in the official test split of the Kaggle brain tumour set that are not 512 by 512 pixels, unlike every glioma in its training split. All are byte-identical to files in the `Testing/glioma_tumor` folder of the SARTAJ set (`sartaj_path`), and five show the same scan as an image filed as meningioma in the training split (last column). Models trained on the official split almost never label them glioma (Fig. 6 of the paper). Report accuracy with and without them |
| `summary.csv` | Per dataset: images, clean groups, largest group, official test images and the share that leak, source and licence |
| `checker/check_leakage.py` | Leakage checker (see below) |
| `code/` | The scripts that produced every number in the paper |
| `requirements.txt` | Python packages and versions we used |
| `SHA256SUMS.txt` | Checksums of every file here |

Columns of `splits/<dataset>.csv`:

- `item_id`: our identifier for the image
- `source_path`: path of the image inside the original download; for HAM10000 and the figshare set, the archive that holds it (the file inside is named by `item_id`)
- `sha256`: SHA-256 of the original file bytes (for the figshare set, of the image array inside the .mat file)
- `phash`: 64-bit perceptual hash (imagehash `phash` of the greyscale image; we used imagehash 5.0.3)
- `label`, `official_split`: as given by the dataset (`all` where there is no official split)
- `clean_group`: images with the same number must stay on the same side of any split
- `clean_fold`: 0 to 4, a stratified group-level 5-fold split (scikit-learn `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`). Fold 0 is the clean test set used in the paper for seed 0. Empty for the ISIC 2018 test images, which are kept as an independent test set
- `official_test_leaked`: for images in the official test split, 1 if their clean group also holds an official training image

## How the groups were made

Two images share a group if they are linked, directly or through other images, by any of:

1. an identical file (SHA-256);
2. an identical perceptual hash;
3. an identical perceptual hash after a left-right flip (mirrored copies);
4. a cosine similarity of DINOv2 ViT-S/14 embeddings at or above a cut-off set for each dataset from sheets of 12 sampled pairs per similarity bin, judged by a language model that reads images;
5. the same patient or lesion identifier, where the dataset provides one. For the Kaggle brain tumour set, patient identifiers were recovered from the figshare (Cheng) dataset by comparing picture content (`code/trace_patients.py`).

| Dataset | Embedding cut-off | Patient or lesion IDs |
|---|---|---|
| Kaggle brain tumour MRI (Nickparvar) | 0.95 | recovered from figshare for 4,846 images |
| figshare brain tumour MRI (Cheng) | 0.95 | yes |
| Alzheimer MRI (Kaggle, Hugging Face copy) | 0.975 | none in the dataset |
| Kermany paediatric chest X-ray | 0.994 | yes (numbering may restart between the train and test folders, so links are made within each folder) |
| COVID-19 Radiography Database | 0.994 | no |
| HAM10000 (with the ISIC 2018 test set) | 0.97 | lesion IDs |
| APTOS 2019 (224-px Gaussian-filtered copy) | 0.99 | no |
| BUSI breast ultrasound | 0.95 | no |
| LC25000 histology | k-means with 250 clusters per class (the documented number of source tiles), instead of a cut-off | no |
| NIH malaria cells | none (look-alike cells from different patients are not copies) | patient IDs |

The groups are an approximation. They cannot find same-patient images where a dataset has no patient identifiers (the Alzheimer set in particular), and a cut-off can join different images that look alike or miss heavily edited copies. The paper reports how its results change under stricter and looser rules (Table S1).

## The checker

Needs Python 3.9 or later with numpy, Pillow and imagehash. The `--embed` option also needs torch and timm.

Compare any two folders of images:

```
python checker/check_leakage.py folders --train path/to/train --test path/to/test --out report.csv
python checker/check_leakage.py folders --train path/to/train --test path/to/test --embed --cosine 0.95
```

For one of the ten datasets above, use the released groups (this finds same-patient and near-copy leaks too):

```
python checker/check_leakage.py known --dataset brain_nickparvar_kaggle --train path/to/train --test path/to/test
```

Files are matched to the released groups by SHA-256, or by perceptual hash if they were re-encoded. Files that match neither are listed as not found and not counted.

Test run on the Kaggle brain tumour MRI dataset, Training and Testing folders exactly as downloaded on 2026-12-21:

- `known` mode: 1,457 of 1,600 test images (91.1%) have a group that also has training images, the same figure as in the paper.
- `folders` mode with hashes only: no identical files, 370 test images (23.1%) with the same perceptual hash as a training image, 771 (48.2%) with a mirrored copy in training, 934 (58.4%) with either. (The paper counts 759 mirrored copies because it hashed 256-pixel copies of the images for that step; the checker hashes the originals.)

## Sources and licences of the images

The images are not redistributed here. Each dataset keeps its own licence; the licence shown is the one stated by the source page we downloaded from on 2026-12-21.

| Dataset | Source | Licence stated |
|---|---|---|
| Kaggle brain tumour MRI | Kaggle `masoudnickparvar/brain-tumor-mri-dataset` | CC BY 4.0 |
| figshare brain tumour MRI | figshare, Cheng et al. brain tumour dataset | CC BY 4.0 |
| Alzheimer MRI | Hugging Face `Falah/Alzheimer_MRI` | Apache-2.0 (dataset card) |
| Kermany chest X-ray | Kaggle `paultimothymooney/chest-xray-pneumonia` | Kaggle lists "other"; the original Mendeley Data release is CC BY 4.0 |
| COVID-19 Radiography Database | Kaggle `tawsifurrahman/covid19-radiography-database` | Kaggle lists "copyright-authors" |
| HAM10000 and ISIC 2018 test | Harvard Dataverse | CC BY-NC 4.0 |
| APTOS 2019 (224 px) | Kaggle `sovitrath/diabetic-retinopathy-224x224-gaussian-filtered` | Kaggle lists CC0-1.0; the APTOS 2019 competition rules apply to the source images |
| BUSI | Kaggle `aryashah2k/breast-ultrasound-images-dataset` | Kaggle lists CC0-1.0 |
| LC25000 | Kaggle `andrewmvd/lung-and-colon-cancer-histopathological-images` | Kaggle lists CC BY-SA 4.0 |
| NIH malaria cells | National Library of Medicine, data.lhncbc.nlm.nih.gov | Public NLM data |

Kaggle copies can change. The SHA-256 lookup works only for files identical to the versions we used; the perceptual-hash fallback covers re-encoded copies.

## Licence

The checker and the code are released under the MIT licence (see `LICENSE`). The data files in `splits/`, `lists/`, `literature/` and `models/` and `summary.csv` (our grouping, hashes, file paths and extracted values) are released under CC BY 4.0 (see `LICENSE-DATA.md`). Labels and official splits are copied from the source datasets and, like the images, stay under the licences of those datasets.

## Citation

Please cite the paper (reference to be added on publication). `CITATION.cff` gives the current reference.
