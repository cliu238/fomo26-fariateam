"""
LeJEPA self-supervised pretraining module for 3D brain MRI (FOMO26, Methods track).

This is the pretraining objective behind our Methods-track foundation model. It is an
add-on Lightning module for the challenge-provided `asparagus` framework: it subclasses
asparagus' `SelfSupervisedModule` and replaces the masked-reconstruction objective with
the LeJEPA objective, plus a small auxiliary reconstruction term.

Objective
---------
For each training volume we build V independently augmented 3D views and pass all of them
through the SAME encoder and the SAME projector. There is no teacher network, no
stop-gradient, no momentum/EMA encoder, no predictor head and no masking:

  * encoder forward (bottleneck only) -> global average pool -> [B, feature_dim]
  * shared projector MLP  feature_dim -> 1024 -> 1024 -> proj_dim
  * invariance term : (proj.mean(0) - proj).square().mean()      [pulls views together]
  * SIGReg term     : see sigreg.py                              [prevents collapse]
  * lejepa_loss = lamb * sigreg + (1 - lamb) * invariance

Collapse prevention is entirely SIGReg's job: it pushes the batch distribution of the
projected embeddings towards an isotropic Gaussian, which is what removes the need for
negatives, a teacher, or asymmetric architectural tricks.

The "v3" recipe (the one behind our shipped Methods-track encoder)
------------------------------------------------------------------
Relative to a faithful reimplementation of the paper recipe, our shipped run enables three
things, all exposed as constructor flags so the plain recipe stays reachable:

  1. ``strong_augment=True``   per-view strong augmentation (mandatory sub-crop, small 3D
     rotation, gamma, intensity). With the weak paper-style augmentation the invariance
     term is already near zero at initialisation on 3D brain MRI (the views are too
     similar), so the encoder has little to learn from it.
  2. ``freeze_decoder=False``  the U-Net decoder is trained rather than left at its random
     initialisation.
  3. ``aux_recon_weight=0.1``  a small MSE reconstruction term through that decoder.

What the reconstruction term is actually for. On our evidence it is a stability anchor, not
a transfer lever:

  * with strong augmentation and aux_recon_weight=0 the projector collapses early in
    training, while 0.03 and 0.05 are already stable - so the threshold sits somewhere in
    (0, 0.03], below the 0.1 we shipped;
  * with the weak augmentation of the plain recipe, weight 0 is stable. It is therefore
    strong augmentation that creates the need for the anchor in the first place;
  * raising the weight past 0.1 measurably HURTS downstream brain age (one pretraining run
    per point, 3 finetuning seeds each, internal split, mean absolute error in years:
    0.1 -> 4.14, 0.25 -> 4.57, 0.5 -> 4.74).

It also leaves the decoder trained, which matters because the downstream segmentation tasks
initialise their decoder from the pretrained one. But the driver of this recipe's advantage
appears to be the augmentation, not this term.

Deliberately NOT in this module
-------------------------------
No I-JEPA-style context/target sampling, no predictor head, no bottleneck-grid subsampling,
no stop-gradient on any view, no EMA teacher. Views are symmetric by construction.

References
----------
  * R. Balestriero and Y. LeCun. "LeJEPA: Provable and scalable self-supervised learning
    without the heuristics." arXiv:2511.08544.
  * T. W. Epps and L. B. Pulley. "A test for normality based on the empirical characteristic
    function." Biometrika 70(3), 1983.  (see sigreg.py)
  * A. Munk et al. "AMAES: Augmented masked autoencoder pretraining on public brain MRI data
    for 3D-native segmentation." MICCAI 2024 ADSMI workshop.  (the challenge baseline recipe
    this objective is compared against)

The SIGReg implementation used here (``sigreg.py``) is written from the published equations
cited above; it does not copy the reference implementation of the LeJEPA paper.
"""

import logging
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from torchvision import transforms

from asparagus.modules.lightning_modules.self_supervised import SelfSupervisedModule

from .sigreg import SIGReg


class LeJEPASelfSupervisedModule(SelfSupervisedModule):
    """
    Multi-view invariance + SIGReg pretraining, with an optional auxiliary reconstruction.

    Args (beyond the asparagus `SelfSupervisedModule` arguments):
        model: the backbone. Only ``model.encoder`` is required for the LeJEPA terms;
            ``model.forward`` (encoder -> decoder) is additionally used when
            ``aux_recon_weight > 0``.
        feature_dim: encoder bottleneck width (320 for the challenge's ``resenc_unet_b``).
        proj_dim: projector output width. The downstream tasks never see this space; they
            use the encoder features, so this can be small.
        lamb: weight of the SIGReg term in the LeJEPA loss.
        num_views: V, the number of augmented views per sample (2 are used at validation).
        strong_augment: v3 per-view strong augmentation (see ``_augment_view``).
        freeze_decoder: freeze the U-Net decoder. Must be False when
            ``aux_recon_weight > 0``, otherwise the decoder receives no gradient and
            distributed training reports unused parameters.
        aux_recon_weight: weight of the auxiliary MSE reconstruction term (0 disables it).
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float,
        feature_dim: int = 320,
        proj_dim: int = 128,
        lamb: float = 0.02,
        num_views: int = 4,
        log_images_every_n_epoch: int = 5,
        warmup_epochs: int = 10,
        cosine_period_ratio: float = 1,
        compile_mode: str = None,
        rec_loss_masked_only: bool = False,   # unused; kept for config compatibility
        train_transforms: Optional[transforms.Compose] = None,
        test_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        optimizer: str = "AdamW",
        mlflow_logging: bool = False,
        log_every_n_steps: int = 50,
        weight_decay: float = 3e-5,
        nesterov: bool = True,
        momentum: float = 0.99,
        # ── v3 recipe flags (defaults reproduce the plain paper-style recipe) ──
        strong_augment: bool = False,
        freeze_decoder: bool = True,
        aux_recon_weight: float = 0.0,
    ):
        super().__init__(
            model=model,
            learning_rate=learning_rate,
            log_images_every_n_epoch=log_images_every_n_epoch,
            warmup_epochs=warmup_epochs,
            cosine_period_ratio=cosine_period_ratio,
            compile_mode=compile_mode,
            rec_loss_masked_only=rec_loss_masked_only,
            train_transforms=train_transforms,
            test_transforms=test_transforms,
            val_transforms=val_transforms,
            optimizer=optimizer,
            mlflow_logging=mlflow_logging,
            log_every_n_steps=log_every_n_steps,
            weight_decay=weight_decay,
            nesterov=nesterov,
            momentum=momentum,
        )

        self.feature_dim = feature_dim
        self.proj_dim = proj_dim
        self.lamb = lamb
        self.num_views = num_views
        self.strong_augment = strong_augment
        self.aux_recon_weight = aux_recon_weight

        # Global average pooling: [B, C, D, H, W] -> [B, C, 1, 1, 1] -> [B, C]
        self.pool3d = nn.AdaptiveAvgPool3d(1)

        # Shared projector MLP: feature_dim -> 1024 -> 1024 -> proj_dim.
        # BatchNorm1d after each hidden layer; no normalisation or activation after the
        # final linear, so the projector output distribution is what SIGReg actually sees.
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, proj_dim),
        )

        # SIGReg is the only anti-collapse mechanism in this objective.
        self.sigreg = SIGReg(knots=17)

        # The LeJEPA terms use an encoder-only forward, so with a frozen-off decoder and
        # no reconstruction term the decoder parameters would be unused: freezing them
        # keeps distributed training happy. The v3 recipe instead trains the decoder
        # (freeze_decoder=False) and gives it gradient through the reconstruction term.
        if freeze_decoder and hasattr(self.model, "decoder"):
            for _p in self.model.decoder.parameters():
                _p.requires_grad_(False)

    # ─── Augmentation ────────────────────────────────────────────────────────

    def _augment_view(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate one augmented 3D view of x.

        Weak path (``strong_augment=False``): {128, 160} crop + intensity scaling in
        [0.8, 1.2]. This mirrors the paper-style preview recipe. On 3D brain MRI it makes
        the views nearly identical, so the invariance term starts close to zero.

        Strong path (``strong_augment=True``, the v3 recipe), applied independently per view:
          1. mandatory sub-crop, scale in [0.4, 0.8] of the shortest axis (no identity case)
          2. trilinear resize back to 160^3
          3. 3D rotation of +/-10 degrees per axis
          4. sign-preserving gamma in [0.7, 1.3]  (normalised data contains negatives)
          5. multiplicative intensity in [0.6, 1.4]
        No left-right flip: laterality is clinically meaningful and the challenge baseline
        does not flip either.

        Args:
            x: [B, 1, D, H, W] on the training device.

        Returns:
            [B, 1, 160, 160, 160]
        """
        B, C, D, H, W = x.shape
        device, dtype = x.device, x.dtype

        if not self.strong_augment:
            crop_size = random.choice([128, 160])
            if crop_size < D:
                d0 = random.randint(0, D - crop_size)
                h0 = random.randint(0, H - crop_size)
                w0 = random.randint(0, W - crop_size)
                view = x[:, :, d0:d0 + crop_size, h0:h0 + crop_size, w0:w0 + crop_size]
            else:
                view = x
            if view.shape[2] != 160:
                view = F.interpolate(view, size=(160, 160, 160),
                                     mode="trilinear", align_corners=False)
            scale = torch.empty(B, 1, 1, 1, 1, device=device, dtype=dtype).uniform_(0.8, 1.2)
            return view * scale

        # 1. mandatory sub-crop
        crop_scale = random.uniform(0.4, 0.8)
        crop_size = int(min(D, H, W) * crop_scale)
        d0 = random.randint(0, D - crop_size)
        h0 = random.randint(0, H - crop_size)
        w0 = random.randint(0, W - crop_size)
        view = x[:, :, d0:d0 + crop_size, h0:h0 + crop_size, w0:w0 + crop_size]

        # 2. resize back to 160^3 (a multiple of 32, which the encoder requires)
        view = F.interpolate(view, size=(160, 160, 160),
                             mode="trilinear", align_corners=False)

        # 3. random 3D rotation, composite Rx @ Ry @ Rz
        ax, ay, az = (random.uniform(-10, 10) * math.pi / 180.0 for _ in range(3))
        cx, sx = math.cos(ax), math.sin(ax)
        cy, sy = math.cos(ay), math.sin(ay)
        cz, sz = math.cos(az), math.sin(az)
        R = torch.tensor([
            [ cy * cz,                  -cy * sz,                    sy,         0.0],
            [ sx * sy * cz + cx * sz,   -sx * sy * sz + cx * cz,    -sx * cy,    0.0],
            [-cx * sy * cz + sx * sz,    cx * sy * sz + sx * cz,     cx * cy,    0.0],
        ], device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        grid = F.affine_grid(R, view.shape, align_corners=False)
        view = F.grid_sample(view, grid, mode="bilinear",
                             padding_mode="zeros", align_corners=False)

        # 4. sign-preserving gamma
        gamma = random.uniform(0.7, 1.3)
        view = torch.sign(view) * (view.abs().clamp(min=1e-6) ** gamma)

        # 5. per-sample multiplicative intensity
        scale = torch.empty(B, 1, 1, 1, 1, device=device, dtype=dtype).uniform_(0.6, 1.4)
        view = view * scale

        return view

    # ─── Encoding ────────────────────────────────────────────────────────────

    def _encode_view(self, view: torch.Tensor) -> torch.Tensor:
        """
        Encode one view: encoder forward -> global average pool -> flat embedding.

        Only the encoder is run. A full forward would also run the U-Net decoder at input
        resolution and then discard it, which roughly doubles memory and compute for
        nothing: the invariance and SIGReg terms need only the bottleneck.

        Args:
            view: [B, 1, 160, 160, 160]

        Returns:
            [B, feature_dim]
        """
        enc = self.model.encoder(view)[-1]                # [B, feature_dim, d, h, w]
        emb = self.pool3d(enc).flatten(1)                 # [B, feature_dim]
        return emb

    # ─── training ────────────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        x = batch["image"]   # [B, 1, 160, 160, 160]

        if torch.isnan(x).any():
            logging.warning(f"Skipping batch {batch_idx} due to NaNs in input")
            return None

        if self.global_step == 0:
            with torch.no_grad():
                enc_0 = self.model.encoder(x)[-1]
                logging.info(f"LeJEPA enc shape: {enc_0.shape}")

        # V augmented views, encoded independently
        views = []
        for _ in range(self.num_views):
            view_i = self._augment_view(x)
            views.append(self._encode_view(view_i))

        emb_stacked = torch.stack(views, dim=0)                   # [V, B, feature_dim]
        V, B, _ = emb_stacked.shape
        emb_flat = emb_stacked.reshape(V * B, self.feature_dim)

        proj_flat = self.projector(emb_flat)
        proj = proj_flat.view(V, B, self.proj_dim)                # [V, B, proj_dim]

        # invariance: every view towards the per-sample mean embedding
        inv_loss = (proj.mean(0) - proj).square().mean()

        # anti-collapse
        sigreg_loss = self.sigreg(proj)

        lejepa_loss = sigreg_loss * self.lamb + inv_loss * (1.0 - self.lamb)

        # Auxiliary reconstruction (v3). A fresh view is drawn so the decoder is not
        # simply reproducing a view the encoder terms have already consumed.
        if self.aux_recon_weight > 0.0:
            view_0 = self._augment_view(x)
            recon_pred = self.model.forward(view_0)               # encoder -> decoder
            if isinstance(recon_pred, (tuple, list)):
                recon_pred = recon_pred[0]
            recon_loss = F.mse_loss(recon_pred, view_0)
            total_loss = lejepa_loss + self.aux_recon_weight * recon_loss
        else:
            recon_loss = None
            total_loss = lejepa_loss

        # ─── logging ─────────────────────────────────────────────────────────
        # proj_std and dead_dims are the collapse watchdogs: a collapsing run shows
        # proj_std falling towards 0 and dead_dims rising towards 1.
        with torch.no_grad():
            if self.global_step % self.log_every_n_steps == 0:
                proj_std = proj.std(dim=1).mean().item()
                dead_dims = (proj.std(dim=1) < 0.01).float().mean().item()
                view_variance = proj.var(dim=1).mean().item()

                flat_metrics = {
                    "train/lejepa/lejepa_loss": lejepa_loss.item(),
                    "train/lejepa/total_loss": total_loss.item(),
                    "train/lejepa/inv_loss": inv_loss.item(),
                    "train/lejepa/sigreg_loss": sigreg_loss.item(),
                    "train/lejepa/proj_std": proj_std,
                    "train/lejepa/dead_dims": dead_dims,
                    "train/lejepa/view_variance": view_variance,
                }
                if recon_loss is not None:
                    flat_metrics["train/lejepa/recon_loss"] = recon_loss.item()

                self.log_dict(
                    flat_metrics,
                    sync_dist=True,
                    batch_size=self.trainer.datamodule.batch_size,
                )

                grouped_metrics = {
                    "performance": {
                        "num_views": float(self.num_views),
                        "lamb": float(self.lamb),
                    },
                    "stability": {
                        "proj_std": proj_std,
                        "dead_dims": dead_dims,
                        "lejepa_loss_finite": float(lejepa_loss.isfinite().item()),
                    },
                    "features": {
                        "view_variance": view_variance,
                        "proj_dim": float(self.proj_dim),
                    },
                }
                self.log_dict(
                    self._format_metrics("train", grouped_metrics),
                    sync_dist=True,
                    batch_size=self.trainer.datamodule.batch_size,
                )

        return total_loss

    # ─── validation ──────────────────────────────────────────────────────────

    def validation_step(self, batch, batch_idx):
        x = batch["image"]

        if torch.isnan(x).any():
            logging.warning(f"Skipping batch {batch_idx} due to NaNs in input")
            return None

        # 2 views are enough to watch for collapse and keep validation cheap
        num_val_views = min(2, self.num_views)

        views = []
        for _ in range(num_val_views):
            view_i = self._augment_view(x)
            views.append(self._encode_view(view_i))

        emb_stacked = torch.stack(views, dim=0)
        V, B, _ = emb_stacked.shape
        emb_flat = emb_stacked.reshape(V * B, self.feature_dim)

        proj_flat = self.projector(emb_flat)
        proj = proj_flat.view(V, B, self.proj_dim)

        inv_loss = (proj.mean(0) - proj).square().mean()
        sigreg_loss = self.sigreg(proj)
        lejepa_loss = sigreg_loss * self.lamb + inv_loss * (1.0 - self.lamb)

        assert not torch.isnan(lejepa_loss), "LeJEPA val loss is NaN - check proj_std"

        proj_std = proj.std(dim=1).mean().item()

        val_metrics = {
            "val/lejepa/loss": lejepa_loss.item(),
            "val/lejepa/inv_loss": inv_loss.item(),
            "val/lejepa/sigreg_loss": sigreg_loss.item(),
            "val/lejepa/proj_std": proj_std,
        }
        self.log_dict(
            val_metrics,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )
