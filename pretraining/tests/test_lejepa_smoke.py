"""
Standalone smoke test for the LeJEPA pretraining module.

Runs on CPU in a few seconds and needs only torch + torchvision. It does NOT need the
asparagus framework, a GPU, or any data: the asparagus base class is stubbed and the
backbone is replaced by a tiny convolutional stand-in with the same interface
(``.encoder(x) -> list of feature maps``, ``.forward(x) -> reconstruction``).

What it checks
--------------
1. the v3 configuration builds and a training step returns a finite loss
2. the auxiliary reconstruction term actually reaches the decoder, i.e. the decoder gets
   gradient. This is the whole point of ``freeze_decoder=False`` + ``aux_recon_weight>0``:
   without it the decoder stays at its random initialisation and the downstream
   segmentation tasks inherit nothing from pretraining.
3. with ``aux_recon_weight=0`` and ``freeze_decoder=True`` (the plain paper-style recipe)
   the decoder correctly receives no gradient
4. the validation step runs
5. SIGReg responds to collapse: identical (collapsed) embeddings score far worse than
   isotropic Gaussian ones

Usage:
    python pretraining/tests/test_lejepa_smoke.py
"""

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "pretraining"))


# ─── stub the asparagus base class ───────────────────────────────────────────
# The real parent is asparagus' SelfSupervisedModule (a LightningModule). For a
# dependency-free smoke test we only need the handful of members the LeJEPA module
# touches: self.model, self.log_every_n_steps, self.global_step, self.log_dict,
# self._format_metrics and self.trainer.datamodule.batch_size.
def _install_asparagus_stub() -> None:
    class _StubSelfSupervisedModule(nn.Module):
        def __init__(self, model, learning_rate, log_every_n_steps=50, **_ignored):
            super().__init__()
            self.model = model
            self.learning_rate = learning_rate
            self.log_every_n_steps = log_every_n_steps
            self.global_step = 0
            self.logged = {}
            datamodule = types.SimpleNamespace(batch_size=2)
            self.trainer = types.SimpleNamespace(datamodule=datamodule)

        def log_dict(self, d, **_kwargs):
            self.logged.update(d)

        def _format_metrics(self, split, grouped):
            return {f"{split}/{g}/{k}": v for g, kv in grouped.items() for k, v in kv.items()}

    pkg = types.ModuleType("asparagus")
    mods = types.ModuleType("asparagus.modules")
    lms = types.ModuleType("asparagus.modules.lightning_modules")
    ssl_mod = types.ModuleType("asparagus.modules.lightning_modules.self_supervised")
    ssl_mod.SelfSupervisedModule = _StubSelfSupervisedModule
    for name, mod in [
        ("asparagus", pkg),
        ("asparagus.modules", mods),
        ("asparagus.modules.lightning_modules", lms),
        ("asparagus.modules.lightning_modules.self_supervised", ssl_mod),
    ]:
        sys.modules.setdefault(name, mod)


# ─── tiny stand-in for resenc_unet_b ─────────────────────────────────────────
class _TinyBackbone(nn.Module):
    """Same interface as the challenge backbone, ~1000x smaller."""

    def __init__(self, feature_dim: int = 16):
        super().__init__()
        self.stem = nn.Conv3d(1, 8, 3, stride=2, padding=1)
        self.bottleneck = nn.Conv3d(8, feature_dim, 3, stride=2, padding=1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(feature_dim, 8, 2, stride=2),
            nn.ConvTranspose3d(8, 1, 2, stride=2),
        )

    def encoder(self, x):
        s0 = self.stem(x)
        s1 = self.bottleneck(s0)
        return [s0, s1]          # the module uses [-1], the bottleneck

    def forward(self, x):
        return self.decoder(self.encoder(x)[-1])


def _make_module(**kwargs):
    from lejepa.lejepa_module import LeJEPASelfSupervisedModule

    feature_dim = 16
    return LeJEPASelfSupervisedModule(
        model=_TinyBackbone(feature_dim),
        learning_rate=1e-4,
        feature_dim=feature_dim,
        proj_dim=8,
        num_views=2,
        log_every_n_steps=1,
        **kwargs,
    )


def _batch(batch_size: int = 2, size: int = 32):
    # the module resizes every view to 160^3 internally only when strong_augment is on;
    # a small cube keeps this test fast while exercising the same code path
    return {"image": torch.randn(batch_size, 1, size, size, size)}


def main() -> int:
    torch.manual_seed(0)
    _install_asparagus_stub()

    failures = []

    # 1 + 2: the v3 recipe trains, and the decoder receives gradient
    mod = _make_module(strong_augment=True, freeze_decoder=False, aux_recon_weight=0.1)
    loss = mod.training_step(_batch(), batch_idx=0)
    if loss is None or not torch.isfinite(loss):
        failures.append(f"v3 training_step returned a non-finite loss: {loss}")
    else:
        loss.backward()
        dec_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in mod.model.decoder.parameters()
        )
        enc_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in mod.model.bottleneck.parameters()
        )
        if not dec_grad:
            failures.append("v3: decoder received NO gradient (aux reconstruction is not wired up)")
        if not enc_grad:
            failures.append("v3: encoder received no gradient")
        print(f"CHECK v3-training-step: loss={loss.item():.6f} "
              f"encoder_grad={enc_grad} decoder_grad={dec_grad}")

    # 3: the plain recipe leaves the decoder alone
    plain = _make_module(strong_augment=False, freeze_decoder=True, aux_recon_weight=0.0)
    plain_loss = plain.training_step(_batch(), batch_idx=0)
    if plain_loss is None or not torch.isfinite(plain_loss):
        failures.append(f"plain training_step returned a non-finite loss: {plain_loss}")
    else:
        plain_loss.backward()
        dec_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in plain.model.decoder.parameters()
        )
        if dec_grad:
            failures.append("plain recipe: decoder received gradient but should be frozen")
        print(f"CHECK plain-training-step: loss={plain_loss.item():.6f} decoder_grad={dec_grad}")

    # 4: validation
    mod.validation_step(_batch(), batch_idx=0)
    if "val/lejepa/loss" not in mod.logged:
        failures.append("validation_step did not log val/lejepa/loss")
    else:
        print(f"CHECK validation-step: val_loss={mod.logged['val/lejepa/loss']:.6f} "
              f"proj_std={mod.logged['val/lejepa/proj_std']:.6f}")

    # 5: SIGReg detects collapse
    from lejepa.sigreg import SIGReg

    sig = SIGReg(knots=17)
    healthy = sig(torch.randn(2, 64, 8)).item()
    collapsed = sig(torch.zeros(2, 64, 8) + torch.randn(1, 1, 8) * 1e-4).item()
    if not collapsed > healthy:
        failures.append(f"SIGReg did not penalise collapse (healthy={healthy}, collapsed={collapsed})")
    print(f"CHECK sigreg-collapse-detection: healthy={healthy:.4f} collapsed={collapsed:.4f}")

    print()
    if failures:
        for f in failures:
            print(f"FAILED: {f}")
        print("SMOKE TEST FAILED")
        return 1
    print("SMOKE TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
