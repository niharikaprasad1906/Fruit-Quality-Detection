"""Train and evaluate a ResNet-18 on the 16 fruit image folders."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app_modules.model_loader import CLASS_NAMES, PROJECT_ROOT
from app_modules.resnet_model import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD


def _folder_to_label(folder_name):
    for quality in ("Fresh", "Rotten"):
        if folder_name.startswith(quality):
            fruit = folder_name[len(quality):]
            label = f"{fruit}_{quality}"
            if label in CLASS_NAMES:
                return label
    raise ValueError(f"Unexpected image class folder: {folder_name}")


def _sorted_image_samples(image_folder):
    samples = []
    for image_path, folder_index in image_folder.samples:
        folder_name = image_folder.classes[folder_index]
        samples.append((image_path, CLASS_NAMES.index(_folder_to_label(folder_name))))
    samples.sort(key=lambda sample: (
        Path(sample[0]).name,
        CLASS_NAMES[sample[1]].split("_", 1)[0],
        CLASS_NAMES[sample[1]].split("_", 1)[1],
    ))
    return samples


def _set_samples(dataset, samples):
    dataset.samples = samples
    dataset.imgs = samples
    dataset.targets = [target for _, target in samples]


def _extract_features(model, loader, device):
    features = []
    targets = []
    model.eval()
    with torch.inference_mode():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            features.append(model(images.to(device)).cpu())
            targets.append(labels)
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(
                    f"Extracted image features for "
                    f"{min(batch_index * loader.batch_size, len(loader.dataset))}"
                    f"/{len(loader.dataset)} images.",
                    flush=True,
                )
    return torch.cat(features), torch.cat(targets)


def train(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    data_root = args.data_dir.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Image dataset directory not found: {data_root}")

    evaluation_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])

    evaluation_dataset = datasets.ImageFolder(data_root, transform=evaluation_transform)
    if len(evaluation_dataset.classes) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected exactly {len(CLASS_NAMES)} class folders under {data_root}; "
            f"found {evaluation_dataset.classes}"
        )

    samples = _sorted_image_samples(evaluation_dataset)
    _set_samples(evaluation_dataset, samples)
    targets = np.asarray([target for _, target in samples])
    indices = np.arange(len(samples))

    train_validation_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=targets,
    )
    train_indices, validation_indices = train_test_split(
        train_validation_indices,
        test_size=0.10,
        random_state=42,
        stratify=targets[train_validation_indices],
    )

    image_loader = DataLoader(
        evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.to(device)

    print(f"Dataset: {data_root} ({len(samples)} images, {len(CLASS_NAMES)} classes)", flush=True)
    print(
        f"Split: {len(train_indices)} train, {len(validation_indices)} validation, "
        f"{len(test_indices)} test; device: {device}",
        flush=True,
    )
    print("Extracting frozen ResNet-18 image features...", flush=True)
    features, feature_targets = _extract_features(model, image_loader, device)

    feature_dataset = TensorDataset(features, feature_targets)
    train_loader = DataLoader(
        torch.utils.data.Subset(feature_dataset, train_indices.tolist()),
        batch_size=args.batch_size * 4,
        shuffle=True,
    )
    validation_loader = DataLoader(
        torch.utils.data.Subset(feature_dataset, validation_indices.tolist()),
        batch_size=args.batch_size * 4,
        shuffle=False,
    )
    test_loader = DataLoader(
        torch.utils.data.Subset(feature_dataset, test_indices.tolist()),
        batch_size=args.batch_size * 4,
        shuffle=False,
    )

    classifier = nn.Linear(512, len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=2,
        factor=0.5,
    )
    criterion = nn.CrossEntropyLoss()
    best_validation_loss = float("inf")
    best_state = None

    for epoch in range(args.epochs):
        classifier.train()
        train_loss = 0.0
        for image_features, labels in train_loader:
            image_features = image_features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(image_features), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        classifier.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for image_features, labels in validation_loader:
                image_features = image_features.to(device)
                labels = labels.to(device)
                validation_loss += criterion(classifier(image_features), labels).item() * labels.size(0)

        train_loss /= len(train_indices)
        validation_loss /= len(validation_indices)
        scheduler.step(validation_loss)
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, validation_loss={validation_loss:.4f}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in classifier.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training completed without producing a best model checkpoint.")

    classifier.load_state_dict(best_state)
    model.fc = classifier
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save({
        "architecture": "resnet18",
        "state_dict": checkpoint_state,
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "mean": IMAGE_MEAN,
        "std": IMAGE_STD,
    }, args.output)

    model.eval()
    classifier.eval()
    test_targets = []
    test_predictions = []
    with torch.inference_mode():
        for image_features, labels in test_loader:
            logits = classifier(image_features.to(device))
            test_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            test_targets.extend(labels.tolist())
    accuracy = accuracy_score(test_targets, test_predictions)
    macro_f1 = f1_score(test_targets, test_predictions, average="macro")
    report = classification_report(
        test_targets,
        test_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_path = args.output.with_name("resnet18_classification_report.csv")
    pd.DataFrame(report).transpose().to_csv(report_path)

    print(f"\nTest accuracy: {accuracy * 100:.2f}%")
    print(f"Test macro F1: {macro_f1 * 100:.2f}%")
    print(f"Checkpoint: {args.output}")
    print(f"Classification report: {report_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "Original Image",
        help="Folder containing one subfolder per fruit/quality class.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "best_resnet18_model.pth",
        help="Path for the trained ResNet checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers cannot be negative.")
    return args


if __name__ == "__main__":
    train(parse_args())
