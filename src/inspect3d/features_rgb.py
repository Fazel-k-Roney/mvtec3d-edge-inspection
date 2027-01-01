"""DINOv3 patch embeddings for the RGB branch."""

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RGBFeatureExtractor:
    """Frozen DINOv3 backbone that turns an RGB image into a grid of patch embeddings."""

    def __init__(self, model_id: str = MODEL_ID, image_size: int = 448) -> None:
        self.model = AutoModel.from_pretrained(model_id).eval()
        cfg = self.model.config
        self.n_skip = 1 + cfg.num_register_tokens  # CLS + register tokens
        self.grid = image_size // cfg.patch_size
        self.prep = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Return patch features of shape (grid, grid, dim) for one (H, W, 3) uint8 image."""
        x = self.prep(Image.fromarray(rgb)).unsqueeze(0)
        tokens = self.model(pixel_values=x).last_hidden_state
        patches = tokens[0, self.n_skip :, :]
        if patches.shape[0] != self.grid * self.grid:
            raise ValueError(f"expected {self.grid**2} patch tokens, got {patches.shape[0]}")
        return patches.reshape(self.grid, self.grid, -1).numpy()
