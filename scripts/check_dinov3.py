"""Run DINOv3 ViT-S/16 once on one image and print the token layout."""

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE = "data/mvtec3d/cable_gland/test/hole/rgb/000.png"

model = AutoModel.from_pretrained(MODEL_ID).eval()
cfg = model.config
print("patch size     :", cfg.patch_size)
print("embedding dim  :", cfg.hidden_size)
print("register tokens:", getattr(cfg, "num_register_tokens", "not in config"))

prep = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
x = prep(Image.open(IMAGE).convert("RGB")).unsqueeze(0)
print("input          :", tuple(x.shape))

with torch.inference_mode():
    tokens = model(pixel_values=x).last_hidden_state
print("output tokens  :", tuple(tokens.shape))
print("patch tokens   :", (448 // cfg.patch_size) ** 2, "= 28 x 28 expected")
