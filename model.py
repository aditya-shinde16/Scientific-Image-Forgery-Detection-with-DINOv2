"""Model and prediction code for the Streamlit app.

Same architecture, preprocessing and image-level rule as the notebook:
DINOv2-Base encoder + 3-block convolutional decoder, input 518 x 518,
pixel threshold 0.90 and minimum forged area 500 px (at 518 x 518).
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModel

IMG_SIZE = 518                       # 518 = 37 x 14 -> a 37 x 37 DINOv2 patch grid
DINO_MODEL_ID = "facebook/dinov2-base"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

THRESHOLD = 0.90                     # pixel is forged if probability >= 0.90
MIN_AREA = 500                       # image is tampered if >= 500 forged pixels at 518 x 518

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SegDecoder(nn.Module):
    def __init__(self, in_channels=768):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(384, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(192, 96, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.output_layer = nn.Conv2d(96, 1, kernel_size=1)

    def forward(self, features, output_size=(IMG_SIZE, IMG_SIZE)):
        # 37 -> 74 -> 148 -> 296 -> output_size (518 x 518)
        x = self.block1(features)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.block2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.block3(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.output_layer(x)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)

        return x


class ForgerySegmenter(nn.Module):
    def __init__(self, encoder, img_size=IMG_SIZE):
        super().__init__()

        self.encoder = encoder
        self.img_size = img_size
        self.patch_size = encoder.config.patch_size

        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        self.decoder = SegDecoder(in_channels=encoder.config.hidden_size)

    def encode(self, images):
        # images: [B, 3, H, W] in [0, 1]
        pixel_values = (images - self.pixel_mean) / self.pixel_std
        outputs = self.encoder(pixel_values=pixel_values)

        patch_tokens = outputs.last_hidden_state[:, 1:, :]     # drop the CLS token

        batch_size, number_of_patches, channels = patch_tokens.shape
        grid_h = images.shape[-2] // self.patch_size
        grid_w = images.shape[-1] // self.patch_size

        if grid_h * grid_w != number_of_patches:
            raise ValueError(f"Expected {grid_h}x{grid_w} patch tokens, got {number_of_patches}.")

        # [B, N, C] -> [B, C, H, W]
        return patch_tokens.transpose(1, 2).reshape(batch_size, channels, grid_h, grid_w)

    def forward(self, images):
        features = self.encode(images)
        return self.decoder(features, output_size=(self.img_size, self.img_size))


def load_model(checkpoint_path):
    """Build the model and fill it with the trained Stage 2 weights.

    The Stage 2 checkpoint contains every weight (DINOv2 encoder included), so DINOv2
    is built from its config only; its pretrained weights are not downloaded.
    """
    config = AutoConfig.from_pretrained(DINO_MODEL_ID)
    encoder = AutoModel.from_config(config)
    model = ForgerySegmenter(encoder=encoder, img_size=IMG_SIZE)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint                                          # free memory

    return model.to(device).eval()


def resize_image(image, img_size=IMG_SIZE):
    """PIL image -> 518 x 518 x 3 uint8 array (RGB, bicubic), same as in training."""
    resized = image.convert("RGB").resize((img_size, img_size), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


@torch.inference_mode()
def predict(image, model, threshold=THRESHOLD, min_area=MIN_AREA):
    """Run the model on one PIL image and return the verdict and the mask at original size."""
    original_rgb = np.asarray(image.convert("RGB"))
    original_height, original_width = original_rgb.shape[:2]

    # Same preprocessing as training: resize to 518 x 518, scale to [0, 1]
    x = torch.from_numpy(resize_image(image).astype(np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)

    logits = model(x)
    prob_518 = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    mask_518 = (prob_518 >= threshold).astype(np.uint8)

    predicted_area = int(mask_518.sum())                    # counted at 518 x 518, like min_area
    is_tampered = predicted_area >= min_area

    if not is_tampered:
        mask_518[:] = 0                                     # authentic image -> empty mask

    # Back to the original resolution (nearest neighbour keeps the mask 0/1)
    mask = cv2.resize(mask_518, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
    probability = cv2.resize(prob_518, (original_width, original_height), interpolation=cv2.INTER_LINEAR)

    return {
        "image": original_rgb,
        "is_tampered": bool(is_tampered),
        "mask": mask,
        "probability": probability,                         # raw model confidence, before the area rule
        "forged_area_pct": 100.0 * mask.mean(),
        "predicted_pixels_518": predicted_area,
        "max_probability": float(prob_518.max()),
    }


def make_overlay(image, mask, color=(255, 255, 0), alpha=0.5):
    """Blend the predicted forged region into the image in yellow."""
    overlay = image.astype(np.float32).copy()
    region = mask.astype(bool)
    overlay[region] = (1 - alpha) * overlay[region] + alpha * np.array(color, dtype=np.float32)
    return overlay.astype(np.uint8)


def make_heatmap(probability):
    """Probability map (0-1) -> RGB heatmap (dark = authentic, bright = forged)."""
    scaled = np.clip(probability * 255, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
