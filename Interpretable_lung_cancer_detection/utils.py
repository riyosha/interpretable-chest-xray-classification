import torch
import torch.nn as nn
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import numpy as np
import random

# Set device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Mac GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using NVIDIA GPU (CUDA)")
else:
    device = torch.device("cpu")
    print("Using CPU")

dirs = {
    "train": "nih_exclusive_split/train",
    "val": "nih_exclusive_split/val",
    "test": "nih_exclusive_split/test",
}

transform = {
    "train": transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(
                degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
            ),  # Add shear/zoom
            transforms.CenterCrop(224),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    ),
    "eval": transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    ),
}


def get_resnet18(pretrained=False, out_features=None, path=None):
    model = torchvision.models.resnet18(pretrained=pretrained)
    if out_features is not None:
        model.fc = torch.nn.Linear(in_features=512, out_features=out_features)
    if path is not None:
        model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device)


def get_densenet121(pretrained=False, out_features=None, path=None):
    """Initializes a DenseNet-121 model."""
    weights = "IMAGENET1K_V1" if pretrained else None
    model = torchvision.models.densenet121(weights=weights)
    if out_features is not None:
        # DenseNet's classifier is a single Linear layer
        model.classifier = torch.nn.Linear(
            in_features=model.classifier.in_features, out_features=out_features
        )
    if path is not None:
        model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device)


def get_efficientnet_b2(pretrained=False, out_features=None, path=None):
    """Initializes an EfficientNet-B2 model."""
    weights = "IMAGENET1K_V1" if pretrained else None
    model = torchvision.models.efficientnet_b2(weights=weights)
    if out_features is not None:
        # EfficientNet's classifier is a Sequential module with (dropout, linear)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, out_features)
    if path is not None:
        model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device)


def get_num_correct(preds, labels):
    return preds.argmax(dim=1).eq(labels).sum().item()


def get_all_preds(model, loader):
    model.eval()
    with torch.no_grad():
        all_preds = torch.tensor([], device=device)
        for batch in tqdm(loader, desc="Getting predictions"):
            images, labels = batch
            images = images.to(device, dtype=torch.float32)
            preds = model(images)
            all_preds = torch.cat((all_preds, preds), dim=0)
    return all_preds


def get_confmat(targets, preds):
    stacked = torch.stack(
        (torch.as_tensor(targets, device=device), preds.argmax(dim=1)), dim=1
    ).tolist()
    confmat = torch.zeros(3, 3, dtype=torch.int16)
    for t, p in stacked:
        confmat[t, p] += 1
    return confmat


def get_results(confmat, classes):
    results = {}
    d = confmat.diagonal()

    for i, class_name in enumerate(classes):
        tp = d[i].item()
        fp = confmat[:, i].sum().item() - tp
        fn = confmat[i, :].sum().item() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        results[f"{class_name}_precision"] = precision
        results[f"{class_name}_recall"] = recall
        results[f"{class_name}_f1"] = f1

    total_correct = d.sum().item()
    total_samples = confmat.sum().item()
    results["accuracy"] = total_correct / total_samples if total_samples > 0 else 0

    return results


def fit(
    epochs,
    model,
    criterion,
    optimizer,
    scheduler,
    train_dl,
    valid_dl,
    device,
    save_path="best_model.pth",
):
    """ """
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    train_f1_scores, val_f1_scores = [], []

    best_val_acc = 0.0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 20)

        # --- Training phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_all_preds = []
        train_all_labels = []

        for images, labels in tqdm(train_dl, desc="Training"):
            images, labels = images.to(device, dtype=torch.float32), labels.to(
                device, dtype=torch.long
            )

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_correct += get_num_correct(outputs, labels)
            train_total += labels.size(0)

            preds = outputs.argmax(dim=1)
            train_all_preds.extend(preds.cpu().numpy())
            train_all_labels.extend(labels.cpu().numpy())

        # --- Validation phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_all_preds = []
        val_all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(valid_dl, desc="Validation"):
                images, labels = images.to(device, dtype=torch.float32), labels.to(
                    device, dtype=torch.long
                )
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_correct += get_num_correct(outputs, labels)
                val_total += labels.size(0)

                preds = outputs.argmax(dim=1)
                val_all_preds.extend(preds.cpu().numpy())
                val_all_labels.extend(labels.cpu().numpy())

        # --- Calculate and store metrics for the epoch ---
        epoch_train_loss = train_loss / train_total
        epoch_val_loss = val_loss / val_total
        epoch_train_acc = 100 * train_correct / train_total
        epoch_val_acc = 100 * val_correct / val_total

        # Use the correct sets of labels and predictions for each F1 score
        epoch_train_f1 = (
            f1_score(
                train_all_labels, train_all_preds, average="macro", zero_division=0
            )
            * 100
        )
        epoch_val_f1 = (
            f1_score(val_all_labels, val_all_preds, average="macro", zero_division=0)
            * 100
        )

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accuracies.append(epoch_train_acc)
        val_accuracies.append(epoch_val_acc)
        train_f1_scores.append(epoch_train_f1)
        val_f1_scores.append(epoch_val_f1)

        if scheduler is not None:
            scheduler.step()

        print(
            f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}%, Train F1: {epoch_train_f1:.2f}%"
        )
        print(
            f"Val Loss: {epoch_val_loss:.4f},   Val Acc: {epoch_val_acc:.2f}%,   Val F1: {epoch_val_f1:.2f}%"
        )

        # --- Save best model ---
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), save_path)
            print(f"New best model saved to {save_path}! Val Acc: {best_val_acc:.2f}%")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "best_val_acc": best_val_acc,
        "train_f1_scores": train_f1_scores,
        "val_f1_scores": val_f1_scores,
    }


def wif(id):
    """Worker init function for randomness in multiprocess dataloading"""
    process_seed = torch.initial_seed()
    base_seed = process_seed - id
    ss = np.random.SeedSequence([id, base_seed])
    np.random.default_rng(ss).bit_generator.state


def load_image(path):
    image = Image.open(path).convert("RGB")
    return image


def deprocess_image(image):
    """Denormalize image for visualization"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image * std + mean
    image = torch.clamp(image, 0, 1)
    return image


def save_image(image, path):
    """Save tensor image to file"""
    from torchvision.utils import save_image as torch_save_image

    torch_save_image(image, path)
