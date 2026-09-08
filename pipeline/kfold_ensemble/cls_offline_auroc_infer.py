#!/usr/bin/env python3
"""
cls_offline_auroc_infer.py — post-finetune offline reload of a fold's best.ckpt
+ real softmax class-1 probability extraction per subject.

WHY THIS EXISTS
----------------
asparagus's own cls test path saves ONLY argmax, never probabilities
(`asparagus/modules/lightning_modules/clsreg_module.py::ClassificationModule.
on_test_batch_end`: `prediction = outputs.argmax(1).long()` — the real softmax
logits (`outputs`) are discarded there). The standard `asp_finetune_cls`
test-time JSON can therefore NEVER yield AUROC. A genuine reload-and-forward
pass over each fold's TEST split is required — this script does that, reusing
asparagus's own checkpoint-loading + dataset/transform internals (does NOT
reimplement them).

UNLIKE cluster/frozen_probe_cls.py (which loads only encoder.* into a fresh
1-channel model for a frozen-feature probe), this script loads the FULL
finetuned model (all keys under `model.`, strict=True) — the point is to
reuse the actual trained cls head, not re-fit a new probe.

USAGE
-----
  python3 cls_offline_auroc_infer.py \\
      --checkpoint <run_dir>/checkpoints/best.ckpt \\
      --test-json  <ASPARAGUS_DATA>/<task>/kfold5_fN_TEST.json \\
      --n-modalities 3 --n-classes 2 \\
      --output cluster/kfold_cv/results/<task>_foldN_probs.json \\
      [--task-name CLS002_FOMO26_Infarct]
"""

import argparse
import json
import os

import torch

from asparagus.pipeline.auto_configuration.checkpoint import load_checkpoint_state_dict
from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg
from asparagus.modules.datasets.TrainDataset import ClsRegTestDataset
from asparagus.modules.transforms.presets import CPU_clsreg_val_test_transforms_crop


def _strip_prefixes(sd):
    """
    Strip Lightning 'model.' and torch.compile '_orig_mod.' prefixes.
    Mirrors _strip_prefixes() in cluster/frozen_probe_cls.py.
    """
    out = {}
    for k, v in sd.items():
        k2 = k
        if k2.startswith("model."):
            k2 = k2[len("model."):]
        if k2.startswith("_orig_mod."):
            k2 = k2[len("_orig_mod."):]
        out[k2] = v
    return out


def load_full_finetuned_model(checkpoint_path, n_modalities, n_classes, device):
    """
    Load the FULL finetuned resenc_unet_b_clsreg model (strict=True) — the
    whole point of this script is to reuse the actual trained cls head, not
    re-fit a new probe (unlike frozen_probe_cls.py's encoder-only load).
    """
    state_dict = load_checkpoint_state_dict(checkpoint_path)
    stripped_sd = _strip_prefixes(state_dict)

    model = resenc_unet_b_clsreg(
        input_channels=n_modalities,
        output_channels=n_classes,
        dimensions="3D",
    )
    # strict=True intentional: a silent partial load would be a correctness
    # bug here, not a warning — this MUST be the full finetuned model.
    model.load_state_dict(stripped_sd, strict=True)
    model.eval()
    model = model.to(device)
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Offline reload of a fold's best.ckpt + real softmax class-1 "
                    "probability extraction (asparagus's own cls test path only saves argmax)."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to <run_dir>/checkpoints/best.ckpt")
    parser.add_argument("--test-json", required=True, help="Path to that fold's kfold5_fN_TEST.json (flat list of .pt paths)")
    parser.add_argument("--n-modalities", type=int, required=True, help="input_channels for resenc_unet_b_clsreg")
    parser.add_argument("--n-classes", type=int, required=True, help="output_channels for resenc_unet_b_clsreg")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--task-name", default=None, help="Optional task name to record in the output JSON")
    parser.add_argument("--target-size", type=int, nargs=3, default=[128, 128, 128],
                        help="asparagus default finetune target_size (default 128 128 128)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.test_json):
        raise FileNotFoundError(f"TEST json not found: {args.test_json}")

    print(f"Loading full finetuned model from: {args.checkpoint}")
    model = load_full_finetuned_model(
        args.checkpoint, args.n_modalities, args.n_classes, device
    )
    print("Model loaded (strict=True).")

    with open(args.test_json) as f:
        test_files = json.load(f)
    if not isinstance(test_files, list):
        raise ValueError(f"--test-json must be a flat JSON list of paths, got {type(test_files).__name__}")

    print(f"TEST subjects: n={len(test_files)}")

    target_size = tuple(args.target_size)
    dataset = ClsRegTestDataset(
        files=test_files,
        transforms=CPU_clsreg_val_test_transforms_crop(target_size=target_size),
    )

    per_subject = []
    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            image = item["image"].unsqueeze(0).to(device)
            logits = model(image)
            probs = torch.softmax(logits, dim=1)
            prob_class1 = probs[0, 1].item()
            label_raw = item["CLSREG_label"]
            label = int(label_raw.squeeze().item()) if torch.is_tensor(label_raw) else int(label_raw)

            per_subject.append({
                "file_path": item["file_path"],
                "prob_class1": prob_class1,
                "label": label,
            })

            if i % 10 == 0 or i == len(dataset) - 1:
                print(f"  [{i + 1}/{len(dataset)}] label={label} prob_class1={prob_class1:.4f}")

    output = {
        "task": args.task_name or os.path.basename(os.path.dirname(os.path.dirname(args.test_json))),
        "checkpoint": args.checkpoint,
        "test_json": args.test_json,
        "n": len(per_subject),
        "per_subject": per_subject,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Wrote {len(per_subject)} per-subject probabilities to: {args.output}")


if __name__ == "__main__":
    main()
