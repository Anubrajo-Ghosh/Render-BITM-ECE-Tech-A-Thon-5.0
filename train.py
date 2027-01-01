import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATA_DIR = "dataset"
CHECKPOINT_PATH = "crop_disease_model.pth"  # state_dict used by app.py
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
    val_full_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transform)
    class_names = full_dataset.classes

    if not class_names:
        raise ValueError(f"No class folders found in '{DATA_DIR}'.")

    print("Detected classes (index -> label):", list(enumerate(class_names)))

    # Stratified 70/15/15 split: every class keeps its share in each part
    targets = full_dataset.targets
    train_idx, rest_idx = train_test_split(
        list(range(len(targets))), test_size=0.3, stratify=targets, random_state=42)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=[targets[i] for i in rest_idx], random_state=42)
    train_size = len(train_idx)

    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(val_full_dataset, val_idx), batch_size=BATCH_SIZE)
    test_loader = DataLoader(Subset(val_full_dataset, test_idx), batch_size=BATCH_SIZE)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR)

    best_val_acc = -1.0

    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()  # keep frozen BatchNorm statistics unchanged
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        train_loss = running_loss / max(train_size, 1)
        val_acc = val_correct / max(val_total, 1)
        print(f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")
    # Final score on the untouched test set, using the best checkpoint
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()
    preds, truth = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds.extend(model(images.to(DEVICE)).argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())

    print("\nTest Confusion Matrix:")
    print(confusion_matrix(truth, preds))
    print("\nTest Classification Report:")
    print(classification_report(truth, preds, target_names=class_names, zero_division=0))


if __name__ == "__main__":
    main()