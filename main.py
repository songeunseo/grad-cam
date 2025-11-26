import os
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from pytorch_grad_cam import GradCAM, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision.models import ResNet50_Weights

# ImageNet 클래스 인덱스 → 단어 라벨 (예: “goldfish”, “leopard”, “espresso maker”)
idx_to_label = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]

IMAGENET_MINI_PATH = "/home/tmluser1/.cache/kagglehub/datasets/ifigotin/imagenetmini-1000/versions/1/imagenet-mini/val"

# =========================
# 1. 환경 / 모델 세팅
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ImageNet mean / std
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

mean_tensor = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(device)
std_tensor  = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(device)

# 전처리 그대로
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

to_float_np = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])

# VGG16 모델 로드
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
model.eval()
model.to(device)

# VGG16 마지막 convolution layer
target_layer = model.features[-1]


# =========================
# 2. 유틸 함수들
# =========================

def load_image(path):
    """이미지 로드해서 (원본 float 이미지, 모델 입력 텐서) 둘 다 리턴"""
    img = Image.open(path).convert("RGB")

    img_float = to_float_np(img)
    img_float = np.array(img_float).astype(np.float32) / 255.0  # (H, W, 3), 0~1

    input_tensor = preprocess(img).unsqueeze(0).to(device)      # (1, 3, 224, 224)
    return img_float, input_tensor


def fgsm_attack(model, x_norm, true_label, epsilon):
    """
    x_norm: 정규화된 입력 (이미 preprocess된 상태)
    true_label: 정답 라벨 텐서 (shape: [1])
    epsilon: 공격 강도 (보통 0.01~0.1 정도)
    """
    x = x_norm.clone().detach().requires_grad_(True)

    output = model(x)
    loss = F.cross_entropy(output, true_label)
    model.zero_grad()
    loss.backward()

    # FGSM 업데이트 (정규화된 공간에서)
    x_adv = x + epsilon * x.grad.sign()

    # 정규화된 값이지만, 원래 [0,1] 이미지 범위를 크게 벗어나지 않게 채널별로 clamp
    min_norm = (0.0 - mean_tensor) / std_tensor
    max_norm = (1.0 - mean_tensor) / std_tensor
    x_adv = torch.max(torch.min(x_adv, max_norm), min_norm)

    return x_adv.detach()


def get_prediction(model, x):
    """모델 예측 클래스 인덱스, softmax 출력까지 리턴"""
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
    return pred.item(), probs[0, pred].item()


def compute_cam(model, target_layer, x, target_class, method="gradcam"):
    if method == "gradcam":
        cam = GradCAM(model=model, target_layers=[target_layer])
    elif method == "eigen":
        cam = EigenCAM(model=model, target_layers=[target_layer])
    else:
        raise ValueError("Unknown CAM method")

    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=x, targets=targets)
    return grayscale_cam[0]


def overlay_cam_on_image(img_float, cam_mask, alpha=0.4):
    """
    img_float: (H, W, 3), 0~1
    cam_mask:  (H, W), 0~1
    """
    heatmap = cm.jet(cam_mask)[..., :3]  # (H, W, 3), 0~1
    overlay = heatmap * alpha + img_float * (1 - alpha)
    overlay = np.clip(overlay, 0, 1)
    return overlay


def save_cam_comparison(
    fig_path,
    orig_img,
    adv_img,
    orig_cam,
    orig_cam_eigen,
    adv_cam,
    adv_cam_eigen,
    orig_label,
    adv_label,
    gt_label,
    orig_conf,
    adv_conf,
    orig_correct,
    adv_correct
):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    # ========= Original Row =========
    axes[0, 0].imshow(orig_img)
    axes[0, 0].set_title(
        f"Original\nPred: {orig_label} ({orig_conf:.4f})\nGT: {gt_label}\n{orig_correct}"
    )
    axes[0, 0].axis("off")

    axes[0, 1].imshow(overlay_cam_on_image(orig_img, orig_cam))
    axes[0, 1].set_title("Original + Grad-CAM")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(overlay_cam_on_image(orig_img, orig_cam_eigen))
    axes[0, 2].set_title("Original + Eigen-CAM")
    axes[0, 2].axis("off")

    # ========= Adversarial Row =========
    axes[1, 0].imshow(adv_img)
    axes[1, 0].set_title(
        f"Adversarial\nPred: {adv_label} ({adv_conf:.4f})\nGT: {gt_label}\n{adv_correct}"
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(overlay_cam_on_image(adv_img, adv_cam))
    axes[1, 1].set_title("Adversarial + Grad-CAM")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(overlay_cam_on_image(adv_img, adv_cam_eigen))
    axes[1, 2].set_title("Adversarial + Eigen-CAM")
    axes[1, 2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)

def denormalize_to_image(x_norm):
    """
    정규화된 텐서를 다시 0~1 범위 이미지로 되돌리기.
    x_norm: (1, 3, H, W)
    """
    x = x_norm * std_tensor + mean_tensor   # (1, 3, H, W)
    x = torch.clamp(x, 0.0, 1.0)
    x = x[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
    return x


# =========================
# 3. 메인 루프
# =========================

def run_experiment(image_paths, gt_map, epsilon=0.03):
    for img_path in image_paths:
        print("=" * 80)
        print(f"Image: {img_path}")

        orig_img_float, input_tensor = load_image(img_path)

        # Ground truth label
        gt_class = gt_map[img_path]
        gt_label = idx_to_label[gt_class]

        # Original pred
        orig_pred, orig_conf = get_prediction(model, input_tensor)
        orig_label = idx_to_label[orig_pred]
        orig_correct = "✓ Correct" if orig_pred == gt_class else "✗ Wrong"

        # Generate adversarial
        true_label = torch.tensor([orig_pred], dtype=torch.long, device=device)
        adv_tensor = fgsm_attack(model, input_tensor, true_label, epsilon)

        # Adv pred
        adv_pred, adv_conf = get_prediction(model, adv_tensor)
        adv_label = idx_to_label[adv_pred]
        adv_correct = "✓ Correct" if adv_pred == gt_class else "✗ Wrong"

        # CAMs
        orig_cam = compute_cam(model, target_layer, input_tensor, orig_pred, "gradcam")
        orig_cam_eigen = compute_cam(model, target_layer, input_tensor, orig_pred, "eigen")

        adv_cam = compute_cam(model, target_layer, adv_tensor, adv_pred, "gradcam")
        adv_cam_eigen = compute_cam(model, target_layer, adv_tensor, adv_pred, "eigen")

        adv_img_float = denormalize_to_image(adv_tensor)

        # Save
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join("results", f"{base_name}_cam_compare.png")

        save_cam_comparison(
            out_path,
            orig_img_float,
            adv_img_float,
            orig_cam,
            orig_cam_eigen,
            adv_cam,
            adv_cam_eigen,
            orig_label,
            adv_label,
            gt_label,
            orig_conf,
            adv_conf,
            orig_correct,
            adv_correct
        )

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    from torchvision import datasets
    import random

    dataset = datasets.ImageFolder(IMAGENET_MINI_PATH)
    gt_map = {path: label for path, label in dataset.samples}

    TARGET_CLASS_NAMES = [
        "Labrador_retriever", "golden_retriever", "German_shepherd",
        "tabby", "Siamese_cat",
        "tench", "goldfish",
        "goose", "hen", "cock",
        "fire_engine", "ambulance", "sports_car"
    ]

    selected_paths = []

    for img_path, label in dataset.samples:
        class_name = idx_to_label[label]
        if class_name in TARGET_CLASS_NAMES:
            selected_paths.append(img_path)

    # 20장만 무작위 선택
    IMAGE_PATHS = random.sample(selected_paths, min(20, len(selected_paths)))

    run_experiment(IMAGE_PATHS, gt_map, epsilon=0.03)