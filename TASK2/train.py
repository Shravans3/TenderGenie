import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, random_split
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fashion_model import FashionCNN, REJECT_CLASS_INDEX
from fashion_preprocessing import preprocess_image


BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001


def build_datasets(data_folder: Path):
    image_transform = transforms.Compose(
        [
            transforms.Lambda(preprocess_image),
            transforms.ToTensor(),
        ]
    )

    fashion_train_full = datasets.FashionMNIST(
        root=data_folder,
        train=True,
        download=True,
        transform=image_transform,
    )
    fashion_test = datasets.FashionMNIST(
        root=data_folder,
        train=False,
        download=True,
        transform=image_transform,
    )
    fashion_train, fashion_validation = random_split(
        fashion_train_full,
        [55000, 5000],
        generator=torch.Generator().manual_seed(42),
    )

    reject_train_full = datasets.MNIST(
        root=data_folder,
        train=True,
        download=True,
        transform=image_transform,
        target_transform=lambda _: REJECT_CLASS_INDEX,
    )
    reject_test = datasets.MNIST(
        root=data_folder,
        train=False,
        download=True,
        transform=image_transform,
        target_transform=lambda _: REJECT_CLASS_INDEX,
    )
    reject_train, reject_validation = random_split(
        reject_train_full,
        [55000, 5000],
        generator=torch.Generator().manual_seed(43),
    )

    return (
        ConcatDataset([fashion_train, reject_train]),
        ConcatDataset([fashion_validation, reject_validation]),
        ConcatDataset([fashion_test, reject_test]),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

    return total_loss / total_samples, correct / total_samples


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_folder = Path(__file__).resolve().parent
    data_folder = project_folder / "data"
    checkpoint_folder = project_folder / "checkpoints"
    checkpoint_folder.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_folder / "best_model.pth"
    log_path = project_folder / "training_log.csv"

    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "validation_loss",
                "validation_accuracy",
                "test_accuracy",
            ]
        )
        log_file.flush()

        train_dataset, validation_dataset, test_dataset = build_datasets(data_folder)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        model = FashionCNN().to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        best_validation_loss = float("inf")

        print("Device:", device)
        for epoch in range(EPOCHS):
            train_loss = train_one_epoch(
                model,
                train_loader,
                loss_fn,
                optimizer,
                device,
            )
            validation_loss, validation_accuracy = evaluate(
                model,
                validation_loader,
                loss_fn,
                device,
            )
            writer.writerow(
                [
                    epoch + 1,
                    f"{train_loss:.6f}",
                    f"{validation_loss:.6f}",
                    f"{validation_accuracy:.6f}",
                    "",
                ]
            )
            log_file.flush()

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} "
                f"Validation Loss: {validation_loss:.4f} "
                f"Validation Accuracy: {validation_accuracy:.4f}"
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": validation_loss,
                    },
                    checkpoint_path,
                )
                print("Best checkpoint saved.")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            loss_fn,
            device,
        )
        writer.writerow(
            [
                "final_test",
                "",
                f"{test_loss:.6f}",
                "",
                f"{test_accuracy:.6f}",
            ]
        )
        log_file.flush()

        print("Best epoch:", checkpoint["epoch"])
        print(f"Final test loss: {test_loss:.4f}")
        print(f"Final test accuracy: {test_accuracy:.2%}")
        print("Training log:", log_path)
        print("Best checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()
