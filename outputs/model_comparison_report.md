# MobileNetV2 Baseline and PlantDoc Adaptation Comparison

## Summary

The approved 5-epoch adaptation completed on the RTX 2050 with batch size 8 and no CUDA out-of-memory errors. It improved results on this PlantDoc test cohort, while slightly reducing PlantVillage test performance. These results do not establish broad real-world generalization: PlantDoc is small, some labels are ambiguous, and its test set informed the decision to investigate adaptation. Treat the result as an encouraging exploratory comparison and confirm on a newly collected external test set.

The original checkpoint remains unchanged. The adapted checkpoint is [best_mobilenetv2_plantdoc_adapted.pth](../models/best_mobilenetv2_plantdoc_adapted.pth).

## Test-set results

All macro and weighted metrics below use a fixed label set of all 38 model output classes, with zero-support labels contributing zero to macro averages. Confusion matrices are 38x38. PlantDoc predictions outside the cohort's mapped targets are counted as incorrect and reported separately.

| Evaluation set | Checkpoint | Images | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PlantVillage held-out test | Original | 5,431 | 97.83% | 97.34% | 96.54% | 96.85% | 97.81% | 5,313 |
| PlantVillage held-out test | Adapted | 5,431 | 97.07% | 94.74% | 96.85% | 95.51% | 97.12% | 5,272 |
| PlantDoc strict primary (14 classes) | Original | 115 | 20.00% | 12.50% | 6.80% | 6.88% | 19.74% | 23 |
| PlantDoc strict primary (14 classes) | Adapted | 115 | 33.04% | 16.85% | 12.50% | 13.05% | 34.15% | 38 |
| PlantDoc candidate sensitivity (16 classes) | Original | 134 | 22.39% | 14.11% | 8.79% | 8.41% | 21.05% | 30 |
| PlantDoc candidate sensitivity (16 classes) | Adapted | 134 | 32.84% | 20.01% | 14.14% | 14.80% | 34.88% | 44 |

On the strict primary set, outside-mapping predictions fell from 42 to 9. On the 16-class sensitivity set they fell from 32 to 14. The adapted model gained 15 correct predictions on the 115-image primary cohort and 14 on the 134-image sensitivity cohort. PlantVillage accuracy decreased by 0.75 percentage points and weighted F1 by 0.69 points, a measurable retention tradeoff.

The PlantDoc test set contains 8 exact cross-split duplicate pairs with different folder labels among its 11 train/test exact duplicate pairs. All identical PlantDoc training copies in the selected adaptation classes were excluded; one visually confirmed near-duplicate training image and both copies of a within-train conflicting duplicate were also excluded. The PlantVillage model's existing training data had no exact match to PlantDoc test images, and a dHash screen found no PlantDoc-test/PlantVillage-train pair at distance 0 or 1. No PlantDoc test image was used for fitting, validation, early stopping, or checkpoint selection.

## Adaptation configuration

- Start from `models/best_mobilenetv2.pth`; keep all 38 outputs and the original class-index mapping.
- Use only rows marked `train` in the persisted PlantVillage split manifest.
- Use only the 14 conservative PlantDoc training categories. Exclude exact test copies, the visually confirmed near-duplicate, and the within-train exact duplicate pair before creating a stratified validation split.
- Final PlantDoc adaptation split: 974 train / 244 validation images across all 14 classes. The validation split is from PlantDoc train only.
- Sample 8,000 balanced examples per epoch with 75% PlantVillage / 25% PlantDoc domain weighting. Train the classifier and final MobileNetV2 feature block for five epochs.
- Augmentation: RandomResizedCrop (scale 0.80-1.0, ratio 0.80-1.25), horizontal flip, rotation, ColorJitter, and the existing ImageNet normalization.
- Learning rates: 1e-5 for the final feature block and 1e-4 for the classifier; BatchNorm running statistics fixed. Select the checkpoint solely by macro F1 on the PlantDoc-train validation split.
- Best checkpoint: epoch 5, PlantDoc-train validation macro F1 0.4236. The original weights remain intact.

No PlantDoc test predictions were consulted for epoch selection. However, the external baseline gap and error analysis were known when choosing this adaptation experiment, so the final external comparison is exploratory rather than a fully blind/preregistered confirmation.

## Interpretation and remaining risks

- The improvement is real on the evaluated PlantDoc 14-class cohort under the audited mapping, but the sample has only 115 images (4-11 per class). A few images can move the scores substantially.
- PlantVillage retention declined slightly. This is a tradeoff, not a universal model improvement.
- The candidate 16-class result includes generic/mixed categories and is sensitivity-only. The primary metric uses 14 classes; Corn rust, Bell pepper leaf spot, and Corn leaf blight stay provisional.
- The official PlantDoc train/test partition contains duplicate images and cross-label duplicates. Although training duplicates were removed, the test set is not a clean, independent sample from the full PlantDoc collection.
- The baseline test result informed the adaptation choice. A new, untouched external collection from different farms, devices, and seasons is needed for confirmatory generalization claims.
- Softmax confidence is not calibrated for field use. No confidence threshold, abstention policy, or disease-management recommendation was validated.

## Artifacts

- [Domain shift diagnostic](./domain_shift_diagnostic.md)
- [PlantVillage baseline metrics and manifest](./plantvillage_evaluation/baseline_reconstructed_20261214_133915/evaluation_summary.json)
- [PlantDoc baseline primary metrics](./plantdoc_evaluation_corrected/primary_14_class/evaluation_summary.json)
- [PlantDoc adapted primary metrics](./model_comparison/plantdoc_adapted_20261214/plantdoc/primary_14_class/evaluation_summary.json)
- [PlantDoc adapted 16-class sensitivity metrics](./model_comparison/plantdoc_adapted_20261214/plantdoc/candidate_16_class_sensitivity/evaluation_summary.json)
- [PlantVillage adapted test metrics](./model_comparison/plantdoc_adapted_20261214/plantvillage/evaluation_summary.json)
- [Adaptation experiment summary](./plantdoc_adaptation/experiment_20261214_142656/experiment_summary.json)
- [Adaptation training history](./plantdoc_adaptation/experiment_20261214_142656/training_history.csv)
- [PlantDoc adaptation split manifest](./plantdoc_adaptation/experiment_20261214_142656/plantdoc_adaptation_split_manifest.csv)
