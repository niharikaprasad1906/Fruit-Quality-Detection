"""Optional ResNet-18 model loading and image prediction."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import cv2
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


def create_rotten_attention_overlay(
    image: Image.Image,
    model: Any,
    preprocessing: Any,
    class_index: int,
) -> Image.Image:
    """Draw a dotted Grad-CAM attention contour for a ResNet class prediction."""
    torch, _, transforms = _torch_components()
    activations = {}
    gradients = {}

    def capture_activation(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda gradient: gradients.__setitem__("value", gradient))

    input_tensor = preprocessing(image.convert("RGB")).unsqueeze(0)
    hook = model.layer4.register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if not 0 <= class_index < logits.shape[1]:
            raise IndexError(f"Class index {class_index} is out of range.")
        logits[0, class_index].backward()
    finally:
        hook.remove()

    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("ResNet attention activations or gradients were not captured.")

    feature_maps = activations["value"]
    channel_weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((channel_weights * feature_maps).sum(dim=1, keepdim=True))
    heatmap = torch.nn.functional.interpolate(
        heatmap,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    heatmap = heatmap.detach().cpu().numpy()
    maximum = float(heatmap.max())
    if maximum <= 0:
        raise ValueError("ResNet did not produce a distinct attention region for this image.")
    heatmap /= maximum

    crop_mask = (heatmap >= max(float(np.percentile(heatmap, 70)), 0.45)).astype(np.uint8)
    contours, _ = cv2.findContours(
        crop_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        raise ValueError("No distinct attention contour was found for this image.")

    crop_image = transforms.CenterCrop(IMAGE_SIZE)(
        transforms.Resize(256)(image.convert("RGB"))
    )
    crop_array = np.array(crop_image)
    active_pixels = crop_mask.astype(bool)
    highlight_color = np.array([255, 70, 50], dtype=np.float32)
    crop_array[active_pixels] = (
        crop_array[active_pixels].astype(np.float32) * 0.55
        + highlight_color * 0.45
    ).astype(np.uint8)

    for contour in contours:
        points = contour.reshape(-1, 2)
        for point_index in range(0, len(points), 7):
            x, y = points[point_index]
            cv2.circle(crop_array, (int(x), int(y)), 2, (0, 255, 255), -1)

    original = image.convert("RGB")
    resized_width, resized_height = transforms.Resize(256)(original).size
    crop_left = (resized_width - IMAGE_SIZE) // 2
    crop_top = (resized_height - IMAGE_SIZE) // 2
    left = max(0, round(crop_left * original.width / resized_width))
    top = max(0, round(crop_top * original.height / resized_height))
    right = min(
        original.width,
        round((crop_left + IMAGE_SIZE) * original.width / resized_width),
    )
    bottom = min(
        original.height,
        round((crop_top + IMAGE_SIZE) * original.height / resized_height),
    )
    highlighted_crop = Image.fromarray(crop_array).resize(
        (right - left, bottom - top),
        Image.Resampling.LANCZOS,
    )
    overlay = original.copy()
    overlay.paste(highlighted_crop, (left, top))
    return overlay
