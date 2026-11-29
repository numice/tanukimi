#!/usr/bin/env python3
"""
Train a PyTorch CNN for handwritten character recognition using ETL1.

Expected input:
    ETL1/
      ETL1C_01_unpack/
        00000.png
        00001.png
        ...
        metadata.csv
      ETL1C_02_unpack/
        ...
      ...

The AIST unpacker names each PNG using the corresponding CSV row index.
Because unpacker versions can expose different metadata column names, this
script can auto-detect common label columns or accept --label-column explicitly.

Examples:
    python train_etl1_pytorch.py --data-dir ./ETL1
    python train_etl1_pytorch.py --data-dir ./ETL1 --label-column JIS_CODE
    python train_etl1_pytorch.py --data-dir ./ETL1 --epochs 20 --batch-size 128
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

SCRIPT_VERSION = "ETL1-v3-meta-csv-label-fix"


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Different ETL extraction scripts may use different names.
COMMON_LABEL_COLUMNS = (
    "character",
    "char",
    "label",
    "unicode",
    "unicode_char",
    "jis_char",
    "jis_code",
    "jis",
    "code",
    "character_code",
    "code_jis",
    "code_jis_x_0201",
    "ebcdic",
)

COMMON_INDEX_COLUMNS = (
    "index",
    "id",
    "record",
    "record_index",
    "record_number",
    "image",
    "image_index",
    "filename",
    "file_name",
    "path",
)

@dataclass(frozen=True)
class Sample:
    image_path: Path
    raw_label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN character recognizer on unpacked AIST ETL1 data."
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="ETL1 root directory containing *_unpack folders.")
    parser.add_argument("--label-column", type=str, default=None,
                        help="CSV column containing the ground-truth character/code.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Use 0 on Windows if multiprocessing causes errors.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("etl1_model"))
    parser.add_argument("--patience", type=int, default=5,
                        help="Early-stopping patience measured in epochs.")
    parser.add_argument("--no-augmentation", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalise_column_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def choose_label_column(
    fieldnames: list[str],
    rows: list[dict[str, str]],
    explicit_column: str | None,
) -> str:
    """Choose a likely class-label column, preferring non-empty columns."""
    if not fieldnames:
        raise ValueError("The metadata CSV has no header.")

    normalised = {normalise_column_name(name): name for name in fieldnames}

    if explicit_column:
        if explicit_column in fieldnames:
            selected = explicit_column
        else:
            key = normalise_column_name(explicit_column)
            if key not in normalised:
                raise ValueError(
                    f"Label column {explicit_column!r} was not found. "
                    f"Available columns: {fieldnames}"
                )
            selected = normalised[key]

        populated = sum(
            bool(str(row.get(selected, "") or "").strip()) for row in rows
        )
        if populated == 0:
            raise ValueError(
                f"Selected label column {selected!r} is completely empty. "
                f"Available columns: {fieldnames}"
            )
        return selected

    candidates: list[tuple[float, int, str]] = []
    for priority, candidate in enumerate(COMMON_LABEL_COLUMNS):
        original = normalised.get(candidate)
        if original is None:
            continue
        populated = sum(
            bool(str(row.get(original, "") or "").strip()) for row in rows
        )
        ratio = populated / max(len(rows), 1)
        candidates.append((ratio, -priority, original))

    if candidates:
        ratio, _, selected = max(candidates)
        if ratio > 0:
            print(
                f"Using label column {selected!r} "
                f"({ratio:.1%} of rows populated)."
            )
            return selected

    raise ValueError(
        "Could not identify a populated label column.\n"
        f"Available columns: {fieldnames}\n"
        "Open one metadata CSV, find the column containing the character "
        "or character code, and run again using --label-column COLUMN_NAME."
    )


def locate_csv(unpack_dir: Path) -> Path:
    """Locate the ETL1 metadata file, preferring the official meta.csv name."""
    preferred = unpack_dir / "meta.csv"
    if preferred.is_file():
        return preferred

    # Also support case variations such as META.CSV on some systems.
    for candidate in unpack_dir.iterdir():
        if candidate.is_file() and candidate.name.lower() == "meta.csv":
            return candidate

    csv_files = sorted(unpack_dir.glob("*.csv"))
    if not csv_files:
        csv_files = sorted(unpack_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No meta.csv or other CSV file found under {unpack_dir}"
        )

    # Backward-compatible fallback for differently named extraction outputs.
    for candidate in csv_files:
        if candidate.stem.lower() in {"meta", "metadata"}:
            return candidate

    return csv_files[0]


def image_path_for_row(
    unpack_dir: Path,
    row_index: int,
    row: dict[str, str],
) -> Path:
    # First use an explicit filename/path column when present.
    normalised_keys = {
        normalise_column_name(key): key for key in row.keys() if key is not None
    }
    for candidate in COMMON_INDEX_COLUMNS:
        original_key = normalised_keys.get(candidate)
        if original_key is None:
            continue
        value = str(row.get(original_key, "")).strip()
        if not value:
            continue

        direct = unpack_dir / value
        if direct.is_file():
            return direct

        # The field may contain only a numeric image index.
        try:
            number = int(float(value))
        except ValueError:
            continue
        for width in (5, 6, 7, 8):
            for extension in IMAGE_EXTENSIONS:
                candidate_path = unpack_dir / f"{number:0{width}d}{extension}"
                if candidate_path.is_file():
                    return candidate_path

    # Official unpack.py documentation says PNG filename number == CSV row index.
    for width in (5, 6, 7, 8):
        for extension in IMAGE_EXTENSIONS:
            candidate_path = unpack_dir / f"{row_index:0{width}d}{extension}"
            if candidate_path.is_file():
                return candidate_path

    # Last fallback: use sorted images by row position.
    images = sorted(
        path for path in unpack_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if row_index < len(images):
        return images[row_index]

    raise FileNotFoundError(
        f"No image corresponding to CSV row {row_index} in {unpack_dir}"
    )


def clean_label(value: Any) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    return label or None


def discover_samples(
    data_dir: Path,
    explicit_label_column: str | None,
) -> tuple[list[Sample], str]:
    unpack_dirs = sorted(
        path for path in data_dir.rglob("*")
        if path.is_dir() and path.name.lower().endswith("_unpack")
    )
    if not unpack_dirs:
        # Also allow passing a single unpack directory directly.
        if data_dir.is_dir() and list(data_dir.glob("*.csv")):
            unpack_dirs = [data_dir]
        else:
            raise FileNotFoundError(
                f"No *_unpack directories found below {data_dir}. "
                "Run AIST's unpack.py on the ETL1 files first."
            )

    samples: list[Sample] = []
    selected_column: str | None = None

    for unpack_dir in unpack_dirs:
        csv_path = locate_csv(unpack_dir)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"{csv_path} has no CSV header.")

            rows = list(reader)
            print(f"Reading metadata: {csv_path}")
            print(f"CSV columns: {reader.fieldnames}")
            populated_counts = {
                column: sum(
                    bool(str(row.get(column, "") or "").strip())
                    for row in rows
                )
                for column in reader.fieldnames
            }
            print(f"Populated values by column: {populated_counts}")

            current_column = choose_label_column(
                reader.fieldnames,
                rows,
                explicit_label_column,
            )
            if selected_column is None:
                selected_column = current_column

            skipped_empty = 0
            skipped_missing_image = 0

            for row_index, row in enumerate(rows):
                raw_value = row.get(current_column)
                raw_label = clean_label(raw_value)
                if raw_label is None:
                    skipped_empty += 1
                    if skipped_empty <= 3:
                        print(
                            f"Skipping empty label in {csv_path}, "
                            f"CSV row {row_index + 2}, column {current_column!r}."
                        )
                    continue

                try:
                    image_path = image_path_for_row(
                        unpack_dir, row_index, row
                    )
                except FileNotFoundError:
                    skipped_missing_image += 1
                    continue

                samples.append(
                    Sample(image_path=image_path, raw_label=raw_label)
                )

            if skipped_empty or skipped_missing_image:
                print(
                    f"Warning: {csv_path.name}: skipped "
                    f"{skipped_empty} row(s) with empty labels and "
                    f"{skipped_missing_image} row(s) without images."
                )

    if not samples:
        raise RuntimeError("No ETL1 samples were found.")
    assert selected_column is not None
    return samples, selected_column


class ETL1Dataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        samples: list[Sample],
        class_to_index: dict[str, int],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        try:
            with Image.open(sample.image_path) as image:
                image = image.convert("L")
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not read {sample.image_path}: {exc}") from exc

        target = self.class_to_index[sample.raw_label]
        return tensor, target


def stratified_split_indices(
    samples: list[Sample],
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    if validation_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios cannot be negative.")
    if validation_ratio + test_ratio >= 1:
        raise ValueError("validation-ratio + test-ratio must be below 1.")

    by_label: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        by_label.setdefault(sample.raw_label, []).append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []

    for indices in by_label.values():
        rng.shuffle(indices)
        count = len(indices)

        test_count = round(count * test_ratio)
        validation_count = round(count * validation_ratio)

        # Keep at least one training example per class.
        while test_count + validation_count >= count:
            if test_count >= validation_count and test_count > 0:
                test_count -= 1
            elif validation_count > 0:
                validation_count -= 1
            else:
                break

        test_indices.extend(indices[:test_count])
        validation_indices.extend(indices[test_count:test_count + validation_count])
        train_indices.extend(indices[test_count + validation_count:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)
    return train_indices, validation_indices, test_indices


class CharacterCNN(nn.Module):
    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, number_of_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def make_transforms(image_size: int, augment: bool) -> transforms.Compose:
    operations: list[Any] = [
        transforms.Resize((image_size, image_size)),
    ]
    if augment:
        operations.extend([
            transforms.RandomAffine(
                degrees=8,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
                shear=5,
                fill=0,
            ),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,)),
    ])
    return transforms.Compose(operations)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_examples += batch_size

    if total_examples == 0:
        return float("nan"), float("nan")
    return total_loss / total_examples, total_correct / total_examples


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def save_checkpoint(
    path: Path,
    model: nn.Module,
    class_to_index: dict[str, int],
    args: argparse.Namespace,
    label_column: str,
    validation_accuracy: float,
) -> None:
    index_to_class = {
        str(index): label for label, index in class_to_index.items()
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_index": class_to_index,
            "index_to_class": index_to_class,
            "image_size": args.image_size,
            "label_column": label_column,
            "validation_accuracy": validation_accuracy,
        },
        path,
    )


def main() -> int:
    args = parse_args()
    print(f"Running {SCRIPT_VERSION}")
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.data_dir.exists():
        print(f"Error: data directory does not exist: {args.data_dir}", file=sys.stderr)
        return 2

    try:
        samples, label_column = discover_samples(
            args.data_dir, args.label_column
        )
    except Exception as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 2

    classes = sorted({sample.raw_label for sample in samples})
    class_to_index = {label: index for index, label in enumerate(classes)}

    train_indices, validation_indices, test_indices = stratified_split_indices(
        samples=samples,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_dataset = ETL1Dataset(
        samples, class_to_index,
        make_transforms(args.image_size, augment=not args.no_augmentation),
    )
    evaluation_dataset = ETL1Dataset(
        samples, class_to_index,
        make_transforms(args.image_size, augment=False),
    )

    train_subset = Subset(train_dataset, train_indices)
    validation_subset = Subset(evaluation_dataset, validation_indices)
    test_subset = Subset(evaluation_dataset, test_indices)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    pin_memory = device.type == "cuda"

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(train_subset, shuffle=True, **loader_kwargs)
    validation_loader = DataLoader(validation_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_subset, shuffle=False, **loader_kwargs)

    model = CharacterCNN(number_of_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    print(f"Device: {device}")
    print(f"Samples: {len(samples):,}")
    print(f"Classes: {len(classes)}")
    print(f"Label column: {label_column}")
    print(
        f"Split: train={len(train_indices):,}, "
        f"validation={len(validation_indices):,}, test={len(test_indices):,}"
    )

    best_validation_accuracy = -1.0
    epochs_without_improvement = 0
    best_model_path = args.output_dir / "best_etl1_cnn.pt"
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        scheduler.step(validation_accuracy)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.2%} | "
            f"val loss {validation_loss:.4f}, acc {validation_accuracy:.2%}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            epochs_without_improvement = 0
            save_checkpoint(
                best_model_path,
                model,
                class_to_index,
                args,
                label_column,
                validation_accuracy,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)

    print(f"Best validation accuracy: {best_validation_accuracy:.2%}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Saved model: {best_model_path}")

    with (args.output_dir / "classes.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "label_column": label_column,
                "class_to_index": class_to_index,
                "index_to_class": {
                    str(index): label
                    for label, index in class_to_index.items()
                },
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    with (args.output_dir / "training_history.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(history, handle, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())