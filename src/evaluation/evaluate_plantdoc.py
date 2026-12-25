"""Evaluate MobileNetV2 on PlantDoc test images without training on them."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.model_loader import ModelLoader
from src.data.plantdoc_class_mapping import (
    CANDIDATE_CLASS_MAPPING,
    CLASS_MAPPING,
    IMAGE_EXTENSIONS,
    MAPPING_RATIONALE,
    PLANTDOC_TEST,
    PROVISIONAL_MAPPING,
)
from src.evaluation.evaluation_utils import (
    calculate_metrics,
    save_evaluation_artifacts,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plantdoc_evaluation_corrected"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "best_mobilenetv2.pth"


def audit_split_duplicates() -> tuple[list[dict[str, str]], set[str]]:
    """Find byte-identical images crossing or duplicated within PlantDoc splits."""
    split_root = PLANTDOC_TEST.parent
    train_dir = split_root / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"PlantDoc training split is missing: {train_dir}")

    def image_paths(directory: Path) -> list[Path]:
        return sorted(
            (
                path for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.as_posix().casefold(),
        )

    def digest(path: Path) -> str:
        hasher = sha256()
        with path.open("rb") as image_file:
            for block in iter(lambda: image_file.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    train_paths = image_paths(train_dir)
    test_paths = image_paths(PLANTDOC_TEST)
    train_hashes: dict[str, list[Path]] = {}
    test_hashes: dict[str, list[Path]] = {}
    for path in train_paths:
        train_hashes.setdefault(digest(path), []).append(path)
    for path in test_paths:
        test_hashes.setdefault(digest(path), []).append(path)

    rows = []
    duplicated_test_paths = set()
    for test_hash, test_matches in test_hashes.items():
        for test_path in test_matches:
            for train_path in train_hashes.get(test_hash, []):
                duplicated_test_paths.add(test_path.relative_to(PROJECT_ROOT).as_posix())
                rows.append({
                    "duplicate_type": "train_test",
                    "test_path": test_path.relative_to(PROJECT_ROOT).as_posix(),
                    "other_path": train_path.relative_to(PROJECT_ROOT).as_posix(),
                    "test_class": test_path.parent.name,
                    "other_class": train_path.parent.name,
                    "class_labels_match": str(test_path.parent.name == train_path.parent.name),
                    "sha256": test_hash,
                })

    for split_name, index in (
        ("within_train", train_hashes),
        ("within_test", test_hashes),
    ):
        for file_hash, matches in index.items():
            if len(matches) < 2:
                continue
            for first_index, first_path in enumerate(matches[:-1]):
                for second_path in matches[first_index + 1:]:
                    rows.append({
                        "duplicate_type": split_name,
                        "test_path": "",
                        "other_path": (
                            f"{first_path.relative_to(PROJECT_ROOT).as_posix()} | "
                            f"{second_path.relative_to(PROJECT_ROOT).as_posix()}"
                        ),
                        "test_class": "",
                        "other_class": (
                            f"{first_path.parent.name} | {second_path.parent.name}"
                        ),
                        "class_labels_match": str(
                            first_path.parent.name == second_path.parent.name
                        ),
                        "sha256": file_hash,
                    })
    return rows, duplicated_test_paths


def collect_images(mapping: dict[str, str]) -> tuple[list[tuple[Path, str, str]], int]:
    """Collect every supported image from the mapped test folders."""
    records = []
    ignored_entries = 0
    for folder, model_class in mapping.items():
        class_dir = PLANTDOC_TEST / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Mapped PlantDoc class folder is missing: {class_dir}")

        entries = sorted(class_dir.iterdir(), key=lambda path: path.name.casefold())
        if any(path.is_dir() for path in entries):
            raise ValueError(f"Unexpected nested directory in PlantDoc class: {class_dir}")

        images = [
            path for path in entries
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        ignored_entries += sum(
            1 for path in entries
            if path.is_file() and path.suffix.lower() not in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"Mapped PlantDoc class has no supported images: {class_dir}")

        records.extend((path, folder, model_class) for path in images)
    if not records:
        raise ValueError("No PlantDoc images were selected for evaluation.")
    return records, ignored_entries


def predict_images(
    model: torch.nn.Module,
    transform: Callable[[Image.Image], torch.Tensor],
    records: list[tuple[Path, str, str]],
    idx_to_class: dict[int, str],
) -> list[dict[str, object]]:
    """Run inference, surfacing image read failures with the exact path."""
    results = []
    with torch.inference_mode():
        for index, (image_path, folder, actual_class) in enumerate(records, start=1):
            try:
                with Image.open(image_path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0)
            except (OSError, UnidentifiedImageError) as error:
                raise RuntimeError(f"Unable to read evaluation image: {image_path}") from error

            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_index = probabilities.max(dim=1)
            results.append({
                "image": image_path.name,
                "relative_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "plantdoc_folder": folder,
                "actual_class": actual_class,
                "predicted_class": idx_to_class[predicted_index.item()],
                "confidence_percent": round(confidence.item() * 100, 2),
                "correct": actual_class == idx_to_class[predicted_index.item()],
            })
            if index % 20 == 0 or index == len(records):
                print(f"Processed {index}/{len(records)} PlantDoc images")
    return results


def save_cohort(
    cohort_name: str,
    rows: list[dict[str, object]],
    mapping: dict[str, str],
    idx_to_class: dict[int, str],
    ignored_entries: int,
    duplicated_test_paths: set[str],
    output_root: Path,
    checkpoint_path: Path,
) -> None:
    if not rows:
        raise ValueError(f"PlantDoc cohort '{cohort_name}' contains no images.")

    label_ids = list(range(len(idx_to_class)))
    target_names = [idx_to_class[label] for label in label_ids]
    name_to_idx = {name: index for index, name in idx_to_class.items()}
    true_labels = [name_to_idx[str(row["actual_class"])] for row in rows]
    predicted_labels = [name_to_idx[str(row["predicted_class"])] for row in rows]
    metrics, report_frame, matrix = calculate_metrics(
        true_labels,
        predicted_labels,
        label_ids,
        target_names,
    )

    mapped_label_ids = {name_to_idx[model_class] for model_class in mapping.values()}
    outside_count = sum(
        predicted_label not in mapped_label_ids
        for predicted_label in predicted_labels
    )
    output_dir = output_root / cohort_name
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(rows)
    predictions["prediction_outside_mapped_classes"] = [
        name_to_idx[str(row["predicted_class"])] not in mapped_label_ids
        for row in rows
    ]
    predictions.to_csv(output_dir / "prediction_results.csv", index=False)
    predictions.loc[~predictions["correct"]].to_csv(
        output_dir / "incorrect_predictions.csv",
        index=False,
    )
    incorrect_pairs = (
        predictions.loc[~predictions["correct"]]
        .groupby(["actual_class", "predicted_class"], as_index=False)
        .size()
        .sort_values(["size", "actual_class", "predicted_class"], ascending=[False, True, True])
    )
    incorrect_pairs.to_csv(output_dir / "frequent_incorrect_predictions.csv", index=False)

    summary = {
        "dataset": "PlantDoc",
        "evaluation_split": "test",
        "cohort": cohort_name,
        "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "total_images": len(rows),
        "number_of_evaluated_classes": len(mapping),
        "model_output_classes": len(idx_to_class),
        "predictions_outside_mapped_classes": int(outside_count),
        "correct_predictions": int(sum(bool(row["correct"]) for row in rows)),
        "incorrect_predictions": int(sum(not bool(row["correct"]) for row in rows)),
        "ignored_non_image_entries": int(ignored_entries),
        "selected_test_images_with_exact_training_copy": sum(
            str(row["relative_path"]) in duplicated_test_paths for row in rows
        ),
        "metric_definitions": {
            "accuracy": "Correct predictions divided by all selected images.",
            "macro": (
                "Unweighted mean across all 38 model output classes; "
                "zero-support classes contribute zero."
            ),
            "weighted": "Mean across all 38 output classes weighted by true support.",
            "per_class": "Precision, recall, F1, and support for each of the 38 outputs.",
            "confusion_matrix": "38x38; rows are actual model labels and columns predictions.",
            "outside_mapped_classes": (
                "Prediction is a valid model output but not in this cohort's mapped targets."
            ),
            "zero_division": 0,
        },
        "class_mapping": mapping,
        "unmapped_plantdoc_test_folders": sorted(
            path.name for path in PLANTDOC_TEST.iterdir()
            if path.is_dir() and path.name not in mapping
        ),
    }
    save_evaluation_artifacts(
        output_dir,
        metrics,
        report_frame,
        matrix,
        target_names,
        summary,
    )


def main(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    checkpoint_path = checkpoint_path.resolve()
    output_dir = output_dir.resolve()
    if len(CLASS_MAPPING) != 14 or len(CANDIDATE_CLASS_MAPPING) != 16:
        raise ValueError("PlantDoc mapping sizes differ from the audited 14/16 class scopes.")

    model_loader = ModelLoader(checkpoint_path=checkpoint_path)
    model = model_loader.load_model()
    class_to_idx = model_loader.class_to_idx
    idx_to_class = model_loader.idx_to_class
    if class_to_idx is None or idx_to_class is None:
        raise RuntimeError("The model loader did not provide its checkpoint class mapping.")
    if set(idx_to_class) != set(range(38)):
        raise ValueError("The checkpoint must define contiguous indices for all 38 outputs.")
    for mapping in (CLASS_MAPPING, CANDIDATE_CLASS_MAPPING, PROVISIONAL_MAPPING):
        unknown = set(mapping.values()) - set(class_to_idx)
        if unknown:
            raise ValueError(f"PlantDoc mapping contains unknown checkpoint labels: {sorted(unknown)}")

    split_duplicate_rows, duplicated_test_paths = audit_split_duplicates()
    records, ignored_entries = collect_images(CANDIDATE_CLASS_MAPPING)
    if len(records) != 134:
        raise ValueError(
            f"Expected 134 images in the candidate 16-class cohort, found {len(records)}."
        )

    model.eval()
    results = predict_images(model, model_loader.transform, records, idx_to_class)
    primary_rows = [
        row for row in results
        if str(row["plantdoc_folder"]) in CLASS_MAPPING
    ]

    audit_rows = []
    counts = pd.Series([folder for _, folder, _ in records]).value_counts()
    for folder, model_class in CANDIDATE_CLASS_MAPPING.items():
        audit_rows.append({
            "plantdoc_folder": folder,
            "candidate_model_class": model_class,
            "evaluation_status": "primary" if folder in CLASS_MAPPING else "provisional",
            "primary_test_images": int(counts.get(folder, 0)) if folder in CLASS_MAPPING else 0,
            "candidate_test_images": int(counts.get(folder, 0)),
            "audit_rationale": MAPPING_RATIONALE.get(
                folder,
                "Disease name is compatible by name; individual image labels were not independently diagnosed.",
            ),
        })
    for folder, model_class in PROVISIONAL_MAPPING.items():
        if folder not in CANDIDATE_CLASS_MAPPING:
            audit_rows.append({
                "plantdoc_folder": folder,
                "candidate_model_class": model_class,
                "evaluation_status": "provisional_only",
                "primary_test_images": 0,
                "candidate_test_images": sum(
                    1 for path in (PLANTDOC_TEST / folder).iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ) if (PLANTDOC_TEST / folder).is_dir() else 0,
                "audit_rationale": MAPPING_RATIONALE[folder],
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        split_duplicate_rows,
        columns=[
            "duplicate_type",
            "test_path",
            "other_path",
            "test_class",
            "other_class",
            "class_labels_match",
            "sha256",
        ],
    ).to_csv(output_dir / "plantdoc_split_integrity.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(output_dir / "mapping_audit.csv", index=False)

    save_cohort(
        "primary_14_class",
        primary_rows,
        CLASS_MAPPING,
        idx_to_class,
        ignored_entries,
        duplicated_test_paths,
        output_dir,
        checkpoint_path,
    )
    save_cohort(
        "candidate_16_class_sensitivity",
        results,
        CANDIDATE_CLASS_MAPPING,
        idx_to_class,
        ignored_entries,
        duplicated_test_paths,
        output_dir,
        checkpoint_path,
    )
    print(f"Primary 14-class images: {len(primary_rows)}")
    print(f"Candidate 16-class sensitivity images: {len(results)}")
    print(f"PlantDoc reports saved under: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.checkpoint, args.output_dir)
