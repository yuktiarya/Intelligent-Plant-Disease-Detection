# Plant Disease Model Domain-Shift Diagnostic

## Executive findings

The saved MobileNetV2 checkpoint is strong on its reconstructed held-out PlantVillage test set (97.83% accuracy) but weak on the conservative PlantDoc external cohort (20.00% accuracy over 115 images). The gap is consistent with a substantial domain generalization problem, but it is not attributable to domain shift alone: several PlantDoc labels are broad or mixed, the official PlantDoc train/test folders contain exact duplicate images, and the external sample is small.

The documented training notebook reads PlantVillage only; no PlantDoc reference appears in the notebooks or training code, and the PlantDoc evaluator performs inference only. The checkpoint has no source-data manifest, so its provenance cannot be independently proven from the checkpoint file. A SHA-256 comparison found no exact PlantDoc test image in PlantVillage. The PlantDoc split itself is not clean for future adaptation: 11 of its 236 test images have exact byte-identical copies in PlantDoc train, and 8 of those pairs use different class-folder labels.

## Evaluation integrity

- Checkpoint: `models/best_mobilenetv2.pth`; the original checkpoint was not changed.
- Architecture: the training notebook constructs torchvision MobileNetV2, replaces its classifier with `Dropout(0.2)` and `Linear(1280, 38)`, and saves that state. `ModelLoader` creates the same topology with `weights=None` before strictly loading the saved state. The loaded classifier has 38 outputs and the checkpoint mapping is contiguous from 0 to 37.
- Preprocessing: notebook evaluation and `ModelLoader` both convert images to RGB, resize to 224x224, convert to tensor, and normalize with ImageNet mean/std. Training additionally uses horizontal flip, rotation (20 degrees), and ColorJitter; these are not applied at inference. The checkpoint itself does not store preprocessing metadata; the agreement is verified from the notebook and loader source.
- PlantVillage split: the notebook's seeded, stratified 80/10/10 split was reconstructed using the original class sorting and per-folder `iterdir` order. Its validation result exactly matches the checkpoint metadata: 5,329/5,430 = 98.139963%. The replayed test score is 97.8273%, matching the notebook's cached 97.83%. `split_manifest.csv` now preserves the reconstructed assignments.
- PlantDoc evaluation: 134 candidate-mapped test files were readable and processed; no selected file was silently skipped, and there were zero ignored non-image entries. The conservative cohort includes 115 files from 14 classes. The 16-class candidate mapping is retained as a separate sensitivity run.
- No training notebook or training code references PlantDoc. The PlantDoc evaluator performs inference only.

## PlantDoc mapping audit

The original 16-class crosswalk is not fully defensible as a primary set:

- `Corn rust leaf` is a mixed category. Its files include names explicitly identifying common rust and southern rust (for example `0796.40comrust.jpg` and `0796.47southrust.jpg`), so assigning all 10 images to PlantVillage Common Rust is not valid.
- `Bell_pepper leaf spot` is a generic symptom label, not a confirmed pathogen diagnosis for every image. It is retained as provisional rather than mapped uncritically to bacterial spot.
- `Corn leaf blight` remains provisional (12 test images); the category does not establish Northern Leaf Blight.
- The other 14 mappings are compatible by disease name, but this was not an expert re-diagnosis of each source image. Label noise remains possible.

The user's chosen primary cohort is the conservative 14-class set. The original 16-class interpretation is reported only as a sensitivity analysis. See [mapping_audit.csv](./plantdoc_evaluation_corrected/mapping_audit.csv).

## Metric discrepancy and corrected definitions

The previous PlantDoc CSV passed only the 16 true classes to `classification_report`, while the terminal macro metrics were calculated without `labels`, which makes scikit-learn use the union of actual and predicted labels (26 classes in that run). That explains the discrepancy:

| Prior label set | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|
| 16 actual labels (old CSV) | 0.3351 | 0.2088 | 0.1998 |
| 26 observed actual/predicted labels (old terminal) | 0.2062 | 0.1285 | 0.1230 |

Corrected primary metrics use an explicit, fixed label set of all 38 model outputs for accuracy, macro/weighted averages, per-class results, and the 38x38 confusion matrix. Macro averages are unweighted over all 38 labels; a class with zero true support contributes zero. Weighted averages use true support. Predictions into any non-mapped output remain incorrect and are counted as outside the selected mapping. `zero_division=0` is used.

The corrected 16-class sensitivity run has macro precision 0.1411, recall 0.0879, and F1 0.0841 over all 38 outputs. The strict 14-class primary run has macro precision 0.1250, recall 0.0680, and F1 0.0688. Weighted F1 is 0.2105 for the 16-class sensitivity run and 0.1974 for the 14-class primary run.

## Evidence of dataset shift and additional causes

### Image appearance and acquisition

Representative PlantVillage samples are centered individual leaves on nearly uniform gray backgrounds; the four inspected PlantVillage classes contained only 256x256 images. Representative PlantDoc samples show leaves against outdoor/foliage backgrounds, leaf overlap, varied framing and camera angles. Among 38 inspected PlantDoc examples from four mapped folders, dimensions ranged from 115x85 to 4000x3000 pixels, with median width/height of 490x412. These are sample-level observations, not a claim that every image has those properties.

Both training and inference resize directly to 224x224, so non-square PlantDoc examples are stretched to a square. This is consistent with the training configuration but can distort lesion shape and leaf proportions. PlantDoc also shows materially more variation in lighting, background clutter, leaf orientation, scale, and disease severity than the clean PlantVillage examples.

### Small sample size and class support

The PlantVillage dataset has 54,305 images; its class counts range from 152 (`Potato___healthy`) to 5,507 (`Orange___Haunglongbing_(Citrus_greening)`). The notebook stratifies its split.

The external PlantDoc test has 236 images over 27 folders, but the original candidate 16-class subset contains 134 images. The conservative primary cohort contains 115 images; its per-class supports are only 4 to 11. Scores therefore have substantial sampling uncertainty and are sensitive to a few labels. Confident probabilities on incorrect examples should not be read as calibrated confidence.

### Dataset split contamination and label inconsistency

SHA-256 matching across the complete PlantDoc train/test folders found:

- 11 exact train/test duplicate pairs among 236 test images.
- 8 of the 11 pairs are stored under different class folders across splits.
- One additional exact duplicate pair exists within PlantDoc train.
- No exact duplicate pair exists within PlantDoc test, and no exact PlantDoc test file was found in PlantVillage.

A perceptual difference-hash screen (reviewing candidates at Hamming distance 1-4) found a further same-photo/crop pair: a Potato Late Blight test image and a Tomato Late Blight train image differ by one dHash bit. Visual inspection confirms they are the same scene, so this training copy is excluded from adaptation. A second candidate at distance 4 was visually distinct. This is a conservative near-duplicate screen, not proof that no transformed or cropped duplicates exist. The pair decisions are in [plantdoc_near_duplicate_review.csv](./plantdoc_evaluation_corrected/plantdoc_near_duplicate_review.csv).

A dHash screen of all 43,444 PlantVillage training images against the PlantDoc test images found no pair at Hamming distance 0 or 1. This reduces, but does not eliminate, the possibility of transformed duplicates across the two datasets.

These issues do not contaminate the current checkpoint, whose documented training data is PlantVillage only. They do mean PlantDoc train images must be de-duplicated against the complete PlantDoc test split before adaptation. The current adaptation preparation removes all exact test copies in selected training folders, the confirmed near-duplicate, and the within-train exact duplicate pair. See [plantdoc_split_integrity.csv](./plantdoc_evaluation_corrected/plantdoc_split_integrity.csv) and the [PlantDoc adaptation artifacts](./plantdoc_adaptation/).

### Most frequent errors

On the candidate 16-class run, 104/134 predictions are incorrect and 32 predictions (23.9%) fall outside the mapped classes. The most frequent predicted classes are Tomato Late Blight (26/134) and Pepper Bacterial Spot (21/134). Frequent actual-to-predicted pairs include:

- Corn Common Rust -> Corn Northern Leaf Blight: 6 (from the provisional mixed class; do not treat as a valid disease-specific error rate).
- Potato Late Blight -> Tomato Late Blight: 5.
- Potato Early Blight -> Potato Late Blight: 4.
- Apple Scab -> Tomato Septoria: 3.
- Squash Powdery Mildew -> Tomato Late Blight: 3.

On the strict 14-class primary run, 92/115 predictions are incorrect and 42 predictions (36.5%) are outside those 14 mapped targets. Tomato Late Blight remains the most frequent prediction (26/115). Review the full per-image output and pair counts rather than inferring a single cause from these aggregate patterns.

## Adaptation result

After the PlantDoc-train-only adaptation, the strict 14-class PlantDoc test accuracy increased from 20.00% to 33.04%; macro F1 across all 38 outputs increased from 6.88% to 13.05%, and weighted F1 from 19.74% to 34.15%. Correct predictions increased from 23/115 to 38/115, and predictions outside the mapped classes fell from 42 to 9.

On the 16-class sensitivity set, accuracy increased from 22.39% to 32.84%, macro F1 from 8.41% to 14.80%, and weighted F1 from 21.05% to 34.88%. This set includes the provisional generic/mixed labels and must not replace the strict primary result.

PlantVillage accuracy decreased from 97.83% to 97.07% (weighted F1 97.81% to 97.12%). This is a tradeoff. The adapted result is evidence of improvement on this PlantDoc test cohort, not proof of broad real-world generalization: the sample is small, the mapping has uncertainty, and the original external baseline informed the experiment choice. A newly collected external test set is needed for confirmatory claims. See the [model comparison report](./model_comparison_report.md) and [adapted evaluation reports](./model_comparison/).

## Artifacts

- PlantVillage test baseline and split manifest: [evaluation_summary.json](./plantvillage_evaluation/baseline_reconstructed_20261214_133915/evaluation_summary.json), [classification_report.csv](./plantvillage_evaluation/baseline_reconstructed_20261214_133915/classification_report.csv), and [split_manifest.csv](./plantvillage_evaluation/baseline_reconstructed_20261214_133915/split_manifest.csv).
- PlantDoc primary 14-class baseline: [evaluation_summary.json](./plantdoc_evaluation_corrected/primary_14_class/evaluation_summary.json), [classification_report.csv](./plantdoc_evaluation_corrected/primary_14_class/classification_report.csv), and [prediction_results.csv](./plantdoc_evaluation_corrected/primary_14_class/prediction_results.csv).
- PlantDoc original 16-class sensitivity run: [evaluation_summary.json](./plantdoc_evaluation_corrected/candidate_16_class_sensitivity/evaluation_summary.json), [classification_report.csv](./plantdoc_evaluation_corrected/candidate_16_class_sensitivity/classification_report.csv), and [prediction_results.csv](./plantdoc_evaluation_corrected/candidate_16_class_sensitivity/prediction_results.csv).

