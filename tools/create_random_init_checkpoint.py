#!/usr/bin/env python3
"""
Create a randomly initialised checkpoint in asparagus/Lightning format.

This is the RANDOM-INIT CONTROL: a freshly-initialised resenc_unet_b left at PyTorch's default
convolution initialisation (Kaiming-uniform, a=sqrt(5)), finetuned through the identical downstream recipe, is the floor any claim about a
pretrained encoder has to clear. Without it, "the encoder transfers" is unfalsifiable.

It bypasses the asp_pretrain cosine-steps assert that fires at max_samples=1, and saves
directly in Lightning checkpoint format: {"state_dict": {"model.xxx": tensor}}, so the
downstream finetune entry points consume it exactly like a real pretrained checkpoint.

Set FOMO_ROOT to the directory holding the asparagus source; it defaults to the current
directory.

Output: $FOMO_ROOT/cluster/kaiming_random_init/last.ckpt
"""
import os
import sys
import torch

FOMO_ROOT = os.environ.get("FOMO_ROOT", ".")
sys.path.insert(0, os.path.join(FOMO_ROOT, "asparagus"))

from asparagus.modules.networks.resenc_unet import resenc_unet_b

# Create a fresh model with Kaiming initialization (PyTorch default for conv layers)
model = resenc_unet_b(input_channels=1, output_channels=2, dimensions="3D")

# Wrap in Lightning format: {"state_dict": {"model.xxx": tensor, ...}}
state_dict = model.state_dict()
lightning_sd = {f"model.{k}": v for k, v in state_dict.items()}

ckpt = {
    "state_dict": lightning_sd,
    "epoch": 0,
    "global_step": 0,
    "pytorch-lightning_version": "2.4.0",
}

# Save to deterministic path
ckpt_dir = os.path.join(FOMO_ROOT, "cluster", "kaiming_random_init")
os.makedirs(ckpt_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, "last.ckpt")
torch.save(ckpt, ckpt_path)

print(f"Saved Kaiming random-init checkpoint to: {ckpt_path}")
print(f"Keys in state_dict: {len(lightning_sd)}")

# Verify load
loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print(f"Verified load: epoch={loaded['epoch']}, global_step={loaded['global_step']}")
print("Kaiming random-init checkpoint ready.")
