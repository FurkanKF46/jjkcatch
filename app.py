"""
Jujutsu Kaisen Karakter Sınıflandırıcı — Gradio Web Arayüzü
EfficientNet-B0 ile eğitilmiş modeli kullanarak karakter tahmini yapar.

Çalıştırmak için:
    python app.py
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import gradio as gr

# ── Sabitler ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "output", "best_model.pth")
CLASS_NAMES_PATH = os.path.join(SCRIPT_DIR, "output", "class_names.json")
IMG_SIZE = 224

# ── Karakter bilgileri ──
CHARACTER_INFO = {
    "Satoru Gojo": {"emoji": "👁️", "desc": "Limitless ve Six Eyes tekniklerinin sahibi, en güçlü büyücü."},
    "Yuji Itadori": {"emoji": "👊", "desc": "Sukuna'nın ev sahibi, olağanüstü fiziksel güce sahip 1. sınıf büyücü adayı."},
    "Megumi Fushiguro": {"emoji": "🐺", "desc": "Ten Shadows tekniğinin kullanıcısı, Zen'in klanından."},
    "Nobara Kugisaki": {"emoji": "🔨", "desc": "Straw Doll tekniğinin ustası, cesur ve kararlı bir büyücü."},
    "Sukuna": {"emoji": "👹", "desc": "Lanetlerin Kralı, bin yıllık lanetli ruh."},
    "Mahito": {"emoji": "😈", "desc": "Idle Transfiguration tekniğiyle ruhları şekillendiren lanetli ruh."},
    "Kento Nanami": {"emoji": "🕴️", "desc": "Ratio tekniğinin ustası, eski maaşlı çalışan, 1. sınıf büyücü."},
    "Aoi Todo": {"emoji": "💪", "desc": "Boogie Woogie tekniğiyle yer değiştirme yapabilen güçlü büyücü."},
    "Toge Inumaki": {"emoji": "🗣️", "desc": "Cursed Speech tekniğiyle sözleriyle komut verebilen büyücü."},
    "Panda": {"emoji": "🐼", "desc": "Masamichi Yaga'nın yarattığı lanetli ceset, üç çekirdeğe sahip."},
    "Maki Zenin": {"emoji": "🗡️", "desc": "Lanetli enerji olmadan savaşan, olağanüstü fiziksel güce sahip büyücü."},
    "Mai Zenin": {"emoji": "🔫", "desc": "Construction tekniğiyle nesneler yaratabilen Maki'nin ikizi."},
    "Kasumi Miwa": {"emoji": "⚔️", "desc": "Simple Domain kullanan, çalışkan ve mütevazı bir büyücü."},
    "Momo Nishimiya": {"emoji": "🧹", "desc": "Süpürgesiyle uçabilen Kyoto Jujutsu Lisesi öğrencisi."},
    "Junpei Yoshino": {"emoji": "🦎", "desc": "Mahito tarafından manipüle edilen trajik karakter."},
    "Kiyotaka Ijichi": {"emoji": "🚗", "desc": "Jujutsu Yüksekokulu'nun yardımcı yöneticisi ve şoförü."},
    "Noritosho Kamo": {"emoji": "🩸", "desc": "Blood Manipulation tekniğinin kullanıcısı, Kamo klanından."},
    "Civilians": {"emoji": "👥", "desc": "Büyücü olmayan sivil karakterler."},
    "Curse": {"emoji": "👻", "desc": "İnsanların negatif duygularından doğan lanetli ruhlar."},
    "Curse users": {"emoji": "🦹", "desc": "Lanetli enerjiyi kötü amaçlarla kullanan büyücüler."},
    "Sorcerer": {"emoji": "🧙", "desc": "Jujutsu büyücüleri — lanetli enerjiye sahip savaşçılar."},
}


def load_model():
    """Modeli yükle."""
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    model_name = checkpoint.get("model_name", "efficientnet_b0")
    num_classes = checkpoint.get("num_classes", 21)

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "efficientnet_b3":
        model = models.efficientnet_b3(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    class_names = checkpoint.get("class_names", None)
    if class_names is None:
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names_dict = json.load(f)
        class_names = [class_names_dict[str(i)] for i in range(num_classes)]

    best_val_acc = checkpoint.get("best_val_acc", None)
    return model, class_names, best_val_acc


# ── Model yükle (uygulama başlarken bir kez) ──
model, class_names, best_val_acc = load_model()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(image):
    """Tek görsel için tahmin yap."""
    if image is None:
        return {}, ""

    img = Image.fromarray(image).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1).squeeze()

    confidences = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    # En yüksek tahmin için detay kartı
    top_idx = probs.argmax().item()
    top_name = class_names[top_idx]
    top_conf = probs[top_idx].item()
    info = CHARACTER_INFO.get(top_name, {"emoji": "❓", "desc": ""})

    if top_conf >= 0.8:
        seviye = "Yüksek Güven ✅"
    elif top_conf >= 0.5:
        seviye = "Orta Güven ⚠️"
    else:
        seviye = "Düşük Güven ❌"

    detail = (
        f"## {info['emoji']} {top_name}\n\n"
        f"**Güven:** {top_conf:.1%} — {seviye}\n\n"
        f"**Açıklama:** {info['desc']}\n\n"
        f"---\n"
        f"### Top 5 Tahmin\n"
    )
    sorted_probs = sorted(enumerate(probs.tolist()), key=lambda x: x[1], reverse=True)
    for rank, (idx, prob) in enumerate(sorted_probs[:5], 1):
        name = class_names[idx]
        emoji = CHARACTER_INFO.get(name, {"emoji": "❓"})["emoji"]
        bar = "█" * int(prob * 30)
        detail += f"{rank}. {emoji} **{name}** — {prob:.1%} {bar}\n"

    return confidences, detail


def predict_batch(images):
    """Birden fazla görsel için tahmin yap."""
    if not images:
        return ""

    results = []
    for img_path in images:
        img = Image.open(img_path).convert("RGB")
        tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(tensor)
            probs = F.softmax(output, dim=1).squeeze()

        top_idx = probs.argmax().item()
        top_name = class_names[top_idx]
        top_conf = probs[top_idx].item()
        info = CHARACTER_INFO.get(top_name, {"emoji": "❓"})

        filename = os.path.basename(img_path)
        results.append(f"| {filename} | {info['emoji']} {top_name} | {top_conf:.1%} |")

    header = "| Dosya | Tahmin | Güven |\n|---|---|---|\n"
    return header + "\n".join(results)


# ── Karakter listesi ──
char_list_md = "## 🎭 Tanınan Karakterler\n\n"
for name in class_names:
    info = CHARACTER_INFO.get(name, {"emoji": "❓", "desc": ""})
    char_list_md += f"- {info['emoji']} **{name}** — {info['desc']}\n"


# ── Gradio Arayüzü ──
with gr.Blocks(
    title="JJK Karakter Sınıflandırıcı",
    theme=gr.themes.Soft(primary_hue="purple", secondary_hue="blue"),
) as demo:

    gr.Markdown(
        "# 🔮 Jujutsu Kaisen Karakter Sınıflandırıcı\n"
        "EfficientNet-B0 ile Transfer Learning — Fotoğraf yükle, karakteri tanı!"
    )

    with gr.Tab("📸 Tekli Tahmin"):
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Görsel Yükle", type="numpy")
                predict_btn = gr.Button("🔍 Tahmin Et", variant="primary", size="lg")

            with gr.Column(scale=1):
                label_output = gr.Label(label="Olasılıklar", num_top_classes=5)
                detail_output = gr.Markdown(label="Detay")

        predict_btn.click(
            fn=predict,
            inputs=input_image,
            outputs=[label_output, detail_output],
        )
        input_image.change(
            fn=predict,
            inputs=input_image,
            outputs=[label_output, detail_output],
        )

    with gr.Tab("📁 Toplu Tahmin"):
        batch_input = gr.File(
            label="Birden fazla görsel seçin",
            file_count="multiple",
            file_types=["image"],
        )
        batch_btn = gr.Button("🔍 Toplu Tahmin Et", variant="primary")
        batch_output = gr.Markdown(label="Sonuçlar")

        batch_btn.click(
            fn=predict_batch,
            inputs=batch_input,
            outputs=batch_output,
        )

    with gr.Tab("ℹ️ Hakkında"):
        with gr.Row():
            with gr.Column():
                acc_text = f"**En İyi Val Accuracy:** {best_val_acc:.1%}" if best_val_acc else ""
                gr.Markdown(
                    f"## 📊 Model Detayları\n\n"
                    f"- **Mimari:** EfficientNet-B0 (Transfer Learning)\n"
                    f"- **Sınıf Sayısı:** {len(class_names)}\n"
                    f"- **Görsel Boyutu:** {IMG_SIZE}x{IMG_SIZE}\n"
                    f"- **Eğitim:** 2 aşamalı (frozen + fine-tuning)\n"
                    f"- **Optimizasyon:** Adam + CosineAnnealing LR\n"
                    f"{acc_text}"
                )
            with gr.Column():
                gr.Markdown(char_list_md)


if __name__ == "__main__":
    demo.launch()
