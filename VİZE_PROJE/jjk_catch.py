#!/usr/bin/env python3
"""
🔮 Jujutsu Kaisen Karakter Sınıflandırıcı
EfficientNet-B0 ile Transfer Learning — Yerel Bilgisayar Versiyonu

Kullanım:
    python jjk_classifier_local.py

Gerekli kütüphaneler:
    pip install torch torchvision scikit-learn matplotlib seaborn tqdm pillow numpy

Veri seti yapısı (DATA_ROOT değişkenini düzenle):
    jjk-dataset/
    ├── train/
    │   ├── Gojo Satoru/
    │   │   ├── img1.jpg
    │   │   └── ...
    │   └── ...
    └── val/
        ├── Gojo Satoru/
        │   ├── img1.jpg
        │   └── ...
        └── ...
"""

import os
import sys
import copy
import json
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns


# ╔══════════════════════════════════════════════════════════════════╗
# ║  AYARLAR — Bu kısmı kendi ortamına göre düzenle                ║
# ╚══════════════════════════════════════════════════════════════════╝

# Veri seti yolu (yerel bilgisayardaki yol)
# Örnek Windows: r"C:\Users\kullanici\Desktop\jjk-dataset"
# Örnek Linux/Mac: "/home/kullanici/jjk-dataset"
DATA_ROOT = r"C:\Users\furka\OneDrive\Desktop\Derin Öğrenme 2\VİZE_PROJE\clean_jjk_data"

IMG_SIZE = 224
BATCH_SIZE = 32
FREEZE_EPOCHS = 5
FINETUNE_EPOCHS = 10
TOTAL_EPOCHS = FREEZE_EPOCHS + FINETUNE_EPOCHS
LR_FROZEN = 1e-3
LR_FINETUNE = 1e-4
PATIENCE = 5
MODEL_NAME = "efficientnet_b0"  # Alternatifler: efficientnet_b3, resnet50, mobilenet_v3
OUTPUT_DIR = "./output"
NUM_WORKERS = 2  # Windows'ta hata alırsan 0 yap

# ╔══════════════════════════════════════════════════════════════════╗
# ║  YARDIMCI FONKSİYONLAR                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def find_data_dir(root):
    """train/ ve val/ içeren klasörü bulur."""
    if os.path.isdir(os.path.join(root, "train")) and os.path.isdir(os.path.join(root, "val")):
        return root
    for item in os.listdir(root):
        sub = os.path.join(root, item)
        if os.path.isdir(sub):
            if os.path.isdir(os.path.join(sub, "train")) and os.path.isdir(os.path.join(sub, "val")):
                return sub
    return None


def create_model(model_name, num_classes, freeze=True):
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "efficientnet_b3":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "mobilenet_v3":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")

    if freeze:
        for param in model.parameters():
            param.requires_grad = False
        if model_name.startswith("efficientnet"):
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == "resnet50":
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == "mobilenet_v3":
            for param in model.classifier.parameters():
                param.requires_grad = True

    return model


def create_model_v2(model_name, num_classes, dropout=0.4, freeze=True):
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif model_name == "efficientnet_b3":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")

    if freeze:
        for param in model.parameters():
            param.requires_grad = False
        if model_name.startswith("efficientnet"):
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == "resnet50":
            for param in model.fc.parameters():
                param.requires_grad = True
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Val", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total




# ╔══════════════════════════════════════════════════════════════════╗
# ║  ANA PROGRAM                                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

def main():
    # ── 1. GPU Kontrolü ──
    print("=" * 50)
    print("1. GPU KONTROLÜ")
    print("=" * 50)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠ GPU bulunamadı! CPU ile devam ediliyor (daha yavaş olacak).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 2. Veri Seti Kontrolü ──
    print(f"\n{'=' * 50}")
    print("2. VERİ SETİ KONTROLÜ")
    print("=" * 50)

    if not os.path.isdir(DATA_ROOT):
        print(f"⚠ Klasör bulunamadı: {DATA_ROOT}")
        print("DATA_ROOT değişkenini düzenle!")
        sys.exit(1)

    print(f"Ana klasör: {DATA_ROOT}")
    for item in sorted(os.listdir(DATA_ROOT)):
        full_path = os.path.join(DATA_ROOT, item)
        if os.path.isdir(full_path):
            sub_items = os.listdir(full_path)
            print(f"  📁 {item}/ ({len(sub_items)} alt öğe)")
        else:
            print(f"  📄 {item}")

    DATA_DIR = find_data_dir(DATA_ROOT)
    if DATA_DIR:
        print(f"\n✓ Veri seti bulundu: {DATA_DIR}")
        print(f"  Train klasörleri: {sorted(os.listdir(os.path.join(DATA_DIR, 'train')))}")
    else:
        print("\n⚠ train/ ve val/ klasörleri bulunamadı! Yapıyı kontrol et.")
        sys.exit(1)

    # ── 3. Veri Yükleme ──
    print(f"\n{'=' * 50}")
    print("3. VERİ YÜKLEME")
    print("=" * 50)

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transform)
    val_full_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transform)

    class_names = train_dataset.classes
    num_classes = len(class_names)

    # Val'i ikiye böl: validation + test
    val_indices = list(range(len(val_full_dataset)))
    val_idx, test_idx = train_test_split(
        val_indices, test_size=0.5, stratify=val_full_dataset.targets, random_state=42
    )
    val_subset = Subset(val_full_dataset, val_idx)
    test_dataset_copy = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transform)
    test_subset = Subset(test_dataset_copy, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Karakter sayısı: {num_classes}")
    print(f"Train: {len(train_dataset)} | Val: {len(val_subset)} | Test: {len(test_subset)}")
    print(f"\nKarakterler:")
    train_counts = Counter(train_dataset.targets)
    for idx, name in enumerate(class_names):
        print(f"  {name}: {train_counts.get(idx, 0)} resim")

    # Örnek resimler
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for i, ax in enumerate(axes.flat):
        if i < len(class_names):
            class_dir = os.path.join(DATA_DIR, "train", class_names[i])
            imgs = os.listdir(class_dir)
            if imgs:
                img = Image.open(os.path.join(class_dir, imgs[0]))
                ax.imshow(img)
                ax.set_title(class_names[i], fontsize=8)
        ax.axis("off")
    plt.suptitle("Örnek Karakterler", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ornek_karakterler.png"), dpi=150)
    plt.show()

    # ── 4. Model Oluşturma ──
    print(f"\n{'=' * 50}")
    print("4. MODEL OLUŞTURMA")
    print("=" * 50)

    model = create_model(MODEL_NAME, num_classes, freeze=True).to(device)
    print(f"Model: {MODEL_NAME}")
    print(f"Sınıf sayısı: {num_classes}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Eğitilebilir parametreler: {trainable:,} / {total_params:,} ({trainable / total_params * 100:.1f}%)")

    # ── 5. Eğitim v1 ──
    print(f"\n{'=' * 50}")
    print("5. EĞİTİM v1")
    print("=" * 50)

    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_wts = None

    # AŞAMA 1: Frozen
    print(f"\nAŞAMA 1: Son katman eğitimi ({FREEZE_EPOCHS} epoch)")
    print("-" * 50)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FROZEN)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FREEZE_EPOCHS)

    for epoch in range(FREEZE_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        marker = " ✓" if val_acc > best_val_acc else ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch + 1}/{FREEZE_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}{marker}")

    # AŞAMA 2: Fine-tuning
    print(f"\nAŞAMA 2: Tam fine-tuning ({FINETUNE_EPOCHS} epoch)")
    print("-" * 50)

    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.parameters(), lr=LR_FINETUNE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS)
    patience_counter = 0

    for epoch in range(FINETUNE_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            marker = " ✓ YENİ EN İYİ!"
        else:
            patience_counter += 1
            marker = ""

        print(f"Epoch {FREEZE_EPOCHS + epoch + 1}/{TOTAL_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}{marker}")

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping! {PATIENCE} epoch boyunca iyileşme olmadı.")
            break

    print(f"\nEn iyi Val Accuracy: {best_val_acc:.4f}")

    # ── 6. v1 Sonuçlar ──
    print(f"\n{'=' * 50}")
    print("6. v1 SONUÇLAR")
    print("=" * 50)

    # Eğitim grafiği
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_loss"], label="Train", linewidth=2)
    ax1.plot(history["val_loss"], label="Val", linewidth=2)
    ax1.axvline(x=FREEZE_EPOCHS - 0.5, color="gray", linestyle="--", alpha=0.5, label="Fine-tune başlangıcı")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(history["train_acc"], label="Train", linewidth=2)
    ax2.plot(history["val_acc"], label="Val", linewidth=2)
    ax2.axvline(x=FREEZE_EPOCHS - 0.5, color="gray", linestyle="--", alpha=0.5, label="Fine-tune başlangıcı")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Accuracy")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "v1_training_curves.png"), dpi=150)
    plt.show()

    # Test
    model.load_state_dict(best_model_wts)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    # Model kaydet
    torch.save({
        "model_state_dict": best_model_wts,
        "model_name": MODEL_NAME,
        "num_classes": num_classes,
        "class_names": class_names,
        "img_size": IMG_SIZE,
        "best_val_acc": best_val_acc,
    }, os.path.join(OUTPUT_DIR, "best_model.pth"))

    with open(os.path.join(OUTPUT_DIR, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, ensure_ascii=False, indent=2)

    print(f"✓ Model kaydedildi: {os.path.join(OUTPUT_DIR, 'best_model.pth')}")
    print(f"✓ Sınıf isimleri: {os.path.join(OUTPUT_DIR, 'class_names.json')}")

    # Tahmin testi
    model.eval()
    val_dir = os.path.join(DATA_DIR, "val")
    all_images = []
    for cls in class_names:
        cls_dir = os.path.join(val_dir, cls)
        for img_name in os.listdir(cls_dir):
            all_images.append((os.path.join(cls_dir, img_name), cls))

    samples = random.sample(all_images, min(10, len(all_images)))

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    for i, (img_path, true_label) in enumerate(samples):
        img = Image.open(img_path).convert("RGB")
        img_tensor = val_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_tensor)
            probs = F.softmax(output, dim=1)
            conf, pred_idx = torch.max(probs, 1)
            pred_label = class_names[pred_idx.item()]
        ax = axes[i // 5][i % 5]
        ax.imshow(img)
        color = "green" if pred_label == true_label else "red"
        ax.set_title(f"Tahmin: {pred_label}\n({conf.item() * 100:.1f}%)", fontsize=8, color=color)
        ax.axis("off")
    plt.suptitle("Tahmin Sonuçları (Yeşil=Doğru, Kırmızı=Yanlış)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "v1_tahmin_sonuclari.png"), dpi=150)
    plt.show()

    # Confusion Matrix & Detaylı Analiz
    model.load_state_dict(best_model_wts)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Tahmin"):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    cm = confusion_matrix(all_labels, all_preds)
    n = len(class_names)

    fig, ax = plt.subplots(figsize=(max(12, n * 0.6), max(10, n * 0.5)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                linewidths=0.5, linecolor="gray")
    ax.set_xlabel("Tahmin", fontsize=12)
    ax.set_ylabel("Gerçek", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "v1_confusion_matrix.png"), dpi=150)
    plt.show()

    # Karakter bazlı accuracy
    print("=" * 60)
    print("KARAKTER BAZLI ACCURACY (en kötüden en iyiye)")
    print("=" * 60)

    per_class_acc = {}
    for idx, name in enumerate(class_names):
        mask = all_labels == idx
        if mask.sum() > 0:
            acc = (all_preds[mask] == idx).sum() / mask.sum()
            per_class_acc[name] = (acc, mask.sum())

    sorted_acc = sorted(per_class_acc.items(), key=lambda x: x[1][0])
    for name, (acc, count) in sorted_acc:
        bar = "█" * int(acc * 20)
        status = "⚠" if acc < 0.80 else "✓"
        print(f"  {status} {name:<25} {acc * 100:>6.1f}%  ({count} resim)  {bar}")

    print(f"\n{'=' * 60}")
    print("EN ÇOK KARIŞAN KARAKTER ÇİFTLERİ")
    print(f"{'=' * 60}")

    confusion_pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i][j] > 0:
                confusion_pairs.append((class_names[i], class_names[j], cm[i][j]))

    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    for true_name, pred_name, count in confusion_pairs[:10]:
        print(f"  {true_name} → {pred_name} olarak tahmin edilmiş: {count} kez")

    print("\n" + classification_report(all_labels, all_preds, target_names=class_names, digits=3))

   

    

if __name__ == "__main__":
    main()