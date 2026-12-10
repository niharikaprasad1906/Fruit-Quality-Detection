"""Optional ResNet-18 model loading and image prediction."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

try:
    import streamlit as st
except ImportError:
    st = None

from .model_loader import CLASS_NAMES, PROJECT_ROOT, parse_class_label

RESNET_MODEL_PATH = PROJECT_ROOT / "models" / "best_resnet18_model.pth"
IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def _torch_components():
    try:
        import torch
        from torchvision import models, transforms
    except ImportError as exc:
        raise ImportError(
            "ResNet-18 support requires the optional dependencies. "
            "Install them with `py -m pip install -r requirements-resnet.txt`."
        ) from exc
    return torch, models, transforms


def _load_resnet_model(model_path: Path = RESNET_MODEL_PATH):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ResNet-18 checkpoint not found at '{model_path}'. "
            "Train it with `py models/train_resnet.py` first."
        )

    torch, models, transforms = _torch_components()
    checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=True)
    class_names = checkpoint.get("class_names")
    if not isinstance(class_names, list) or set(class_names) != set(CLASS_NAMES):
        raise ValueError(
            "ResNet checkpoint classes do not match the 16 supported fruit-quality classes."
        )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    preprocessing = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])
    return model, preprocessing, class_names


if st is not None:
    load_resnet_model = st.cache_resource(show_spinner=False)(_load_resnet_model)
else:
    load_resnet_model = _load_resnet_model


def predict_resnet_quality(
    image: Image.Image,
    model: Any,
    preprocessing: Any,
    class_names: List[str],
) -> Dict[str, Any]:
    torch, _, _ = _torch_components()
    input_tensor = preprocessing(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0].cpu().numpy()

    predicted_position = int(np.argmax(probabilities))
    class_label = class_names[predicted_position]
    _, fruit, quality = parse_class_label(class_label)
    all_probabilities = []

    for position, probability in enumerate(probabilities):
        label = class_names[position]
        _, class_fruit, class_quality = parse_class_label(label)
        all_probabilities.append({
            "class_index": position,
            "class_label": label,
            "fruit": class_fruit,
            "quality": class_quality,
            "probability": float(probability),
            "probability_percent": round(float(probability) * 100.0, 2),
        })

    all_probabilities.sort(key=lambda result: result["probability"], reverse=True)
    probability_score = float(probabilities[predicted_position])
    is_fresh = quality == "Fresh"

    return {
        "fruit": fruit,
        "quality": quality,
        "class_label": class_label,
        "class_index": predicted_position,
        "probability_score": probability_score,
        "probability_percent": round(probability_score * 100.0, 2),
        "status_color": "#2E7D32" if is_fresh else "#C62828",
        "status_bg": "#E8F5E9" if is_fresh else "#FFEBEE",
        "status_icon": "🌿" if is_fresh else "⚠️",
        "status_badge": "FRESH" if is_fresh else "ROTTEN",
        "all_probabilities": all_probabilities,
        "top_classes": all_probabilities[:3],
    }
