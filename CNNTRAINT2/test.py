
# TASK 2: Train a CNN using PyTorch
# Dataset: FashionMNIST

# 1. Import required libraries
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# 2. Basic configuration
torch.manual_seed(42)

# Use GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

# Create paths for saving files
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
checkpoint_folder = project_folder / "checkpoints"

checkpoint_folder.mkdir(exist_ok=True)
checkpoint_path = checkpoint_folder / "best_model.pth"
log_path = project_folder / "training_log.csv"


# 3. Load the FashionMNIST dataset
transform = transforms.ToTensor()

full_train_dataset = datasets.FashionMNIST(
    root=data_folder,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=data_folder,
    train=False,
    download=True,
    transform=transform
)

# Split training data into 55,000 training and 5,000 validation images
train_dataset, val_dataset = random_split(
    full_train_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)


# 4. Create DataLoaders to load data in batches
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# 5. Define the CNN model
class FashionCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Extract features from images
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Classify the extracted features into 10 classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Create model, loss function and optimizer
model = FashionCNN().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)


# 6. Training function
def train_one_epoch():
    model.train()
    total_loss = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()       # Clear old gradients
        outputs = model(images)     # Make predictions
        loss = loss_fn(outputs, labels)

        loss.backward()             # Calculate gradients
        optimizer.step()            # Update model weights

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / total_samples


# 7. Validation function
def validate():
    model.eval()
    total_loss = 0
    total_samples = 0

    # No gradients are needed during validation
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

    return total_loss / total_samples


# 8. Train the model and save the best checkpoint
best_val_loss = float("inf")

with open(log_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Epoch", "Train Loss", "Validation Loss"])

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch()
        val_loss = validate()

        # Record losses in CSV file
        writer.writerow([epoch + 1, train_loss, val_loss])
        file.flush()

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Save model whenever validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss
            }, checkpoint_path)

            print("Best checkpoint saved!")


# 9. Reload the best saved model
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nBest model reloaded successfully!")
print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["val_loss"])


# 10. Evaluate the model on test data
def test_model():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = (correct / total) * 100
    print(f"\nFinal Test Accuracy: {accuracy:.2f}%")
    return accuracy


test_accuracy = test_model()

print("\n========== TASK 2 COMPLETED ==========")
print("Training log:", log_path)
print("Best checkpoint:", checkpoint_path)
