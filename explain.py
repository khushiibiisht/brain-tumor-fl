# explain.py
# Explainability module for Brain Tumor FL project
# GradCAM — shows WHERE the model looked (heatmap on MRI)
# SHAP    — shows WHICH pixels contributed to the decision

import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import base64
import io
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ─────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# No normalization — needed for overlay visualization
transform_no_norm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']


# ─────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────
def fig_to_base64(fig):
    """Converts matplotlib figure to base64 string for HTML embedding."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight',
                facecolor='#1a1d2e', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


# ─────────────────────────────────────────
# GRADCAM
# ─────────────────────────────────────────
def generate_gradcam(model, img_pil, predicted_class_idx, device):
    """
    Generates GradCAM heatmap showing which MRI regions
    the model focused on to make its prediction.

    Steps:
    1. Forward pass through ResNet-18
    2. Backprop on predicted class score
    3. Average gradients at last conv layer
    4. Weight feature maps by averaged gradients
    5. ReLU + overlay on original image
    """
    # Target = last residual block of ResNet-18
    # Richest spatial features live here
    target_layers = [model.layer4[-1]]

    # Normalized tensor for model inference
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Raw image (0-1) for overlay — no normalization
    img_raw = transform_no_norm(img_pil)
    img_np  = img_raw.permute(1, 2, 0).numpy()
    img_np  = np.clip(img_np, 0, 1).astype(np.float32)

    # Generate GradCAM heatmap
    with GradCAM(model=model, target_layers=target_layers) as cam:
        targets       = [ClassifierOutputTarget(predicted_class_idx)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0]  # remove batch dim → (224, 224)

    # Blend heatmap with original MRI
    visualization = show_cam_on_image(
        img_np,
        grayscale_cam,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET,
        image_weight=0.5
    )

    # Plot 3 panels side by side
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1d2e')

    axes[0].imshow(img_np)
    axes[0].set_title('Original MRI', color='white', fontsize=13, pad=10)
    axes[0].axis('off')

    axes[1].imshow(grayscale_cam, cmap='jet')
    axes[1].set_title('GradCAM Heatmap\n(Red = High Attention)',
                      color='white', fontsize=13, pad=10)
    axes[1].axis('off')

    axes[2].imshow(visualization)
    axes[2].set_title(
        f'Overlay — {CLASS_NAMES[predicted_class_idx]}',
        color='#1D9E75', fontsize=13, pad=10, fontweight='bold'
    )
    axes[2].axis('off')

    plt.suptitle(
        'GradCAM — Model Attention Map\n'
        'Shows which brain regions influenced the prediction',
        color='white', fontsize=12, y=1.02
    )
    plt.tight_layout()
    return fig_to_base64(fig)


# ─────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────
# def generate_shap(model, img_pil, predicted_class_idx, device):
    """
    Generates SHAP pixel contribution map.

    Steps:
    1. Black image as baseline (zero contribution reference)
    2. GradientExplainer measures prediction change
       when each pixel region is masked
    3. Each pixel gets a Shapley credit value
    4. Red = pushed toward prediction
       Blue = pushed against prediction
    """
    import shap

    model.eval()

    # Normalized tensor for model
    img_tensor = transform(img_pil).unsqueeze(0).cpu()

    # Black baseline — SHAP measures difference from this
    background = torch.zeros(1, 3, 224, 224).cpu()

    # GradientExplainer — fastest SHAP method for CNNs
    model_cpu = model.cpu()
    explainer = shap.GradientExplainer(model_cpu, background)

    # Compute SHAP values
    # ranked_outputs=1 → only explain top prediction
    # nsamples=50 → estimation samples
    shap_values = explainer.shap_values(
        img_tensor,
        ranked_outputs=1,
        nsamples=50
    )
    # Move model back to GPU after SHAP is done
    model.to(device)
    # ── FIX: robust shape handling ──────────────────────
    # shap_values can be:
    #   list of arrays → take index 0
    #   single array   → use directly
    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values

    # Convert to numpy
    if isinstance(sv, torch.Tensor):
        sv = sv.detach().cpu().numpy()
    else:
        sv = np.array(sv)

    # Squeeze out all size-1 dimensions safely
    sv = sv.squeeze()

    # Handle remaining dimensions
    # Expected final shape before sum: (H, W, C) or (C, H, W)
    if sv.ndim == 4:
        # (batch, C, H, W) → take first item
        sv = sv[0]

    if sv.ndim == 3:
        # Could be (C, H, W) or (H, W, C)
        if sv.shape[0] == 3:
            # (C, H, W) → (H, W, C)
            sv = np.transpose(sv, (1, 2, 0))
        # Now (H, W, C) — sum across channels
        sv_sum = sv.sum(axis=2)
    elif sv.ndim == 2:
        # Already (H, W)
        sv_sum = sv
    else:
        raise ValueError(f'Unexpected SHAP array shape: {sv.shape}')
    # ── End fix ─────────────────────────────────────────

    # Raw image for overlay
    img_raw = transform_no_norm(img_pil)
    img_np  = img_raw.permute(1, 2, 0).numpy()
    img_np  = np.clip(img_np, 0, 1).astype(np.float32)

    # Plot 3 panels
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1d2e')

    # Panel 1 — Original MRI
    axes[0].imshow(img_np)
    axes[0].set_title('Original MRI', color='white', fontsize=13, pad=10)
    axes[0].axis('off')

    # Panel 2 — SHAP heatmap
    max_val = np.abs(sv_sum).max()
    if max_val == 0:
        max_val = 1  # prevent division by zero
    im = axes[1].imshow(
        sv_sum,
        cmap='RdBu_r',
        vmin=-max_val,
        vmax=max_val
    )
    axes[1].set_title(
        'SHAP Values\nRed=Supports | Blue=Opposes',
        color='white', fontsize=13, pad=10
    )
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3 — SHAP overlay on MRI
    axes[2].imshow(img_np, alpha=0.6)
    axes[2].imshow(
        sv_sum,
        cmap='RdBu_r',
        alpha=0.5,
        vmin=-max_val,
        vmax=max_val
    )
    axes[2].set_title(
        f'SHAP Overlay — {CLASS_NAMES[predicted_class_idx]}',
        color='#1D9E75', fontsize=13, pad=10, fontweight='bold'
    )
    axes[2].axis('off')

    plt.suptitle(
        'SHAP — Pixel Contribution Map\n'
        'Shows which pixels drove the prediction decision',
        color='white', fontsize=12, y=1.02
    )
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_shap(model, img_pil, predicted_class_idx, device):
    import shap

    model.eval()

    img_tensor = transform(img_pil).unsqueeze(0).cpu()
    background = torch.zeros(1, 3, 224, 224)

    # Keep track of the original device
    original_device = next(model.parameters()).device

    try:
        model_cpu = model.cpu()
        explainer = shap.GradientExplainer(model_cpu, background)

        # ranked_outputs returns SHAP values AND output indexes
        result = explainer.shap_values(
            img_tensor,
            ranked_outputs=1,
            nsamples=20
        )

        if isinstance(result, tuple):
            shap_values, output_indexes = result
        else:
            shap_values = result

        # Select the first explained output
        if isinstance(shap_values, list):
            sv = shap_values[0]
        else:
            sv = shap_values

        # Convert safely to NumPy
        if isinstance(sv, torch.Tensor):
            sv = sv.detach().cpu().numpy()
        else:
            sv = np.asarray(sv)

        # Remove batch and singleton output dimensions
        sv = np.squeeze(sv)

        # Convert pixel contributions to (H, W)
        if sv.ndim == 3:
            if sv.shape[0] == 3:
                # (C, H, W) -> (H, W, C)
                sv = np.transpose(sv, (1, 2, 0))
                sv_sum = np.sum(sv, axis=-1)
            elif sv.shape[-1] == 3:
                # (H, W, C)
                sv_sum = np.sum(sv, axis=-1)
            else:
                raise ValueError(
                    f"Unexpected SHAP dimensions: {sv.shape}"
                )
        elif sv.ndim == 2:
            sv_sum = sv
        else:
            raise ValueError(
                f"Unexpected SHAP shape after squeeze: {sv.shape}"
            )

        # Restore model device before plotting
        model.to(original_device)

        # Prepare original MRI
        img_raw = transform_no_norm(img_pil)
        img_np = img_raw.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1).astype(np.float32)

        # Plot results
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        fig.patch.set_facecolor('#1a1d2e')

        axes[0].imshow(img_np)
        axes[0].set_title('Original MRI', color='white')
        axes[0].axis('off')

        max_val = float(np.max(np.abs(sv_sum)))
        if max_val < 1e-12:
            max_val = 1.0

        im = axes[1].imshow(
            sv_sum,
            cmap='RdBu_r',
            vmin=-max_val,
            vmax=max_val
        )
        axes[1].set_title(
            'SHAP Values\nRed = Supports | Blue = Opposes',
            color='white'
        )
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(img_np, alpha=0.6)
        axes[2].imshow(
            sv_sum,
            cmap='RdBu_r',
            alpha=0.5,
            vmin=-max_val,
            vmax=max_val
        )
        axes[2].set_title(
            f'SHAP Overlay — {CLASS_NAMES[predicted_class_idx]}',
            color='#1D9E75',
            fontweight='bold'
        )
        axes[2].axis('off')

        plt.suptitle(
            'SHAP — Pixel Contribution Map',
            color='white'
        )
        plt.tight_layout()

        return fig_to_base64(fig)

    finally:
        # Ensure the model is restored even if SHAP fails
        model.to(original_device)

# ─────────────────────────────────────────
# COMBINED — called by Flask app.py
# ─────────────────────────────────────────
def explain_prediction(model, img_pil, predicted_class_idx, device):
    """
    Runs both GradCAM and SHAP.
    Returns dict with base64 encoded PNG images.
    """
    results = {}

    try:
        print('Generating GradCAM...')
        results['gradcam'] = generate_gradcam(
            model, img_pil, predicted_class_idx, device
        )
        print('GradCAM done!')
    except Exception as e:
        print(f'GradCAM error: {e}')
        results['gradcam']       = None
        results['gradcam_error'] = str(e)

    try:
        print('Generating SHAP (20-30 seconds)...')
        results['shap'] = generate_shap(
            model, img_pil, predicted_class_idx, device
        )
        print('SHAP done!')
    except Exception as e:
        print(f'SHAP error: {e}')
        results['shap']       = None
        results['shap_error'] = str(e)

    return results


# ─────────────────────────────────────────
# TEST — python explain.py
# ─────────────────────────────────────────
if __name__ == '__main__':
    import sys
    import os
    sys.path.append('.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    from model import get_model
    model = get_model(device)

    if os.path.exists('logs/global_weights.npy'):
        ndarrays    = np.load('logs/global_weights.npy', allow_pickle=True)
        params_dict = zip(model.state_dict().keys(), ndarrays)
        state_dict  = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
        print('Loaded FL weights!')

    model.eval()

    test_dirs = [
        'data/Testing/glioma',
        'data/Testing/meningioma',
        'data/Testing/notumor',
        'data/Testing/pituitary'
    ]

    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            images = [f for f in os.listdir(test_dir)
                      if f.lower().endswith(('.jpg','.jpeg','.png'))]
            if images:
                img_path = os.path.join(test_dir, images[0])
                img      = Image.open(img_path).convert('RGB')
                print(f'\nTesting with: {img_path}')

                img_tensor = transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs   = torch.nn.functional.softmax(outputs, dim=1)
                    conf, pred = probs.max(1)

                print(f'Prediction: {CLASS_NAMES[pred.item()]} '
                      f'({conf.item()*100:.1f}%)')

                results = explain_prediction(model, img, pred.item(), device)

                os.makedirs('logs/explanations', exist_ok=True)
                cls_name = test_dir.split('/')[-1]

                if results.get('gradcam'):
                    path = f'logs/explanations/gradcam_{cls_name}.png'
                    with open(path, 'wb') as f:
                        f.write(base64.b64decode(results['gradcam']))
                    print(f'GradCAM saved → {path}')

                if results.get('shap'):
                    path = f'logs/explanations/shap_{cls_name}.png'
                    with open(path, 'wb') as f:
                        f.write(base64.b64decode(results['shap']))
                    print(f'SHAP saved → {path}')

                break

    print('\nexplain.py working correctly!')