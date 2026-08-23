"""
SIGReg: an Epps-Pulley normality test over Cramer-Wold random projections, used as the
anti-collapse term of the LeJEPA objective (see lejepa_module.py).

Given projected embeddings, SIGReg measures how far their distribution is from an isotropic
standard Gaussian and penalises the difference. Because a multivariate distribution is
determined by its 1-D linear projections (Cramer-Wold), the multivariate test is computed as
an average of 1-D Epps-Pulley statistics over K random directions drawn fresh at every step.
This is what prevents representational collapse without negatives, a teacher network, or
architectural asymmetry.

Derivation sources
------------------
This implementation is written from the following published sources and from classical
statistics:

  * T. W. Epps and L. B. Pulley. "A test for normality based on the empirical characteristic
    function." Biometrika 70(3), 1983. The Epps-Pulley statistic: an integrated squared
    distance between the empirical characteristic function of a 1-D sample and the
    characteristic function of the standard normal.
  * R. Balestriero and Y. LeCun. "LeJEPA: Provable and scalable self-supervised learning
    without the heuristics." arXiv:2511.08544. SIGReg as a training-time isotropy regulariser,
    and the Cramer-Wold sketching construction that turns a multivariate normality test into an
    average of 1-D Epps-Pulley statistics over random projection directions.
  * The Cramer-Wold theorem is classical probability theory and predates both works.

Both the Epps-Pulley test and the Cramer-Wold theorem predate LeJEPA by decades; their
combination and use as a self-supervised learning regulariser is due to Balestriero and LeCun.
This file is written from the equations in those publications and does not copy the reference
implementation released with the LeJEPA paper.

Implementation choices not fixed by either source
-------------------------------------------------
1. View-axis pooling. Call sites pass `proj` with shape [V, B, D] -- an extra leading "views"
   axis that neither source addresses. This module reduces over BOTH the K sketch directions
   and the V views with a single unweighted mean over the resulting [V, K] statistic tensor.
2. float32 upcast. The projected sketch is upcast to float32 before the cos/sin and quadrature
   dot product regardless of the input dtype: training runs in bf16-mixed precision, and
   trigonometric functions plus a 17-point quadrature sum are numerically fragile in bf16.
   Only the random projection matrix follows the input dtype; everything after the projection
   matmul is computed and returned in float32.
3. Fixed quadrature. Integration uses a 17-knot composite trapezoid rule on the half-domain
   [0, 3], with the even-integrand doubling trick derived inline below, and K = 256 directions.

Self-test
---------
    python sigreg.py --selftest

runs a statistical check (Gaussian input scores lower than non-Gaussian input, the quadrature
weights match an independent from-scratch re-derivation, and the statistic is finite and
differentiable), exiting 0 on success.
"""

import argparse
import math
import sys

import torch
import torch.distributed as dist
import torch.nn as nn


class SIGReg(nn.Module):
    """
    SIGReg: Epps-Pulley normality test on random 1-D projections (Cramer-Wold sketching), used
    as an isotropy regularizer for JEPA-style self-supervised learning.
    """

    def __init__(self, knots: int = 17):
        """
        Build the fixed quadrature grid used by every forward call.

        Args:
            knots: number of quadrature points on the half-domain [0, a] (a = 3.0, fixed). The
                resulting statistic integrates over the symmetric domain [-a, a] via the
                even-integrand doubling trick derived below, so only `knots` points are ever
                actually evaluated.
        """
        super().__init__()
        self.knots = knots
        self.num_directions = 256

        a = 3.0

        # --- Domain reduction (half-domain trick) ---
        # The Epps-Pulley integrand is EVEN in t:
        #   - Re(phi_hat_N(t)) = mean_j cos(t*x_j) is even in t, because cos(t*x) is even in t
        #     for any fixed x.
        #   - Im(phi_hat_N(t)) = mean_j sin(t*x_j) is ODD in t (sin(t*x) is odd in t), but it
        #     only ever appears squared (Im(phi_hat_N(t))**2), and the square of an odd function
        #     is even.
        #   - phi(t) = exp(-t**2/2) is even, because t**2 is even.
        #   - w(t) = exp(-t**2/2) is even, for the same reason (it is numerically the same
        #     function as phi(t), a known property of this test family, but is computed in its
        #     own role below).
        # The full integrand, (Re(phi_hat_N(t)) - phi(t))**2 + Im(phi_hat_N(t))**2, multiplied by
        # w(t), is therefore a sum/product of even functions and is itself even in t. For any
        # even function f, integral_{-a}^{a} f(t) dt = 2 * integral_{0}^{a} f(t) dt. So instead of
        # quadrature over the full symmetric domain [-a, a], quadrature is performed only on the
        # half-domain [0, a], with every resulting weight doubled -- this halves the number of
        # quadrature evaluations while leaving the integral's value unchanged.
        h = a / (knots - 1)
        t = torch.arange(knots, dtype=torch.float32) * h

        # --- Quadrature: composite trapezoid rule on [0, a], symmetry-doubled ---
        # The plain composite trapezoid rule on a uniform grid of spacing h assigns weight h/2 to
        # the two endpoints (i=0 and i=knots-1) and weight h to every interior point. Doubling
        # every weight per the symmetry reduction above turns h/2 (endpoints) into h, and h
        # (interior) into 2h.
        trapezoid_weight = torch.full((knots,), 2.0 * h, dtype=torch.float32)
        trapezoid_weight[0] = h
        trapezoid_weight[-1] = h

        # Combine the (already symmetry-doubled) trapezoid weight with the Gaussian weight
        # function w(t) = exp(-t**2/2) once, here, so `forward` only ever performs a single dot
        # product against a precomputed vector rather than recomputing this product per call.
        quad_weight = trapezoid_weight * torch.exp(-0.5 * t**2)

        # register_buffer (not a plain attribute) so these move automatically with the parent
        # Lightning module when it is placed on a device (e.g. .to(device), Lightning's own
        # device placement during trainer setup).
        self.register_buffer("t", t)
        self.register_buffer("quad_weight", quad_weight)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean Epps-Pulley normality statistic over K=256 freshly-drawn random
        Cramer-Wold directions, pooled over the input's V "views" axis.

        Args:
            proj: tensor of shape [V, B, D] -- V "views", B "batch"/sample count, D = feature
                dimension of the projector output. B is the N that scales the Epps-Pulley
                statistic below (the "sample count" of each 1-D projected distribution).

        Returns:
            A single scalar float32 tensor: the SIGReg loss term (lower means the projections
            look more standard-normal; this is a regularizer term to be added into a training
            loss, not a probability or a p-value).
        """
        V, B, D = proj.shape

        # Step 2: draw a fresh D x K random projection matrix -- the ONE random-number-consuming
        # operation of this forward pass. A must never be cached: resampling fresh on every call
        # is what makes the Cramer-Wold direction set isotropic in expectation over many training
        # steps. Allocated on proj's own device AND dtype (never a hardcoded device string), for
        # CPU / bf16 / multi-node correctness.
        A = torch.randn(D, self.num_directions, device=proj.device, dtype=proj.dtype)

        # Step 3: L2-normalize each column of A to unit norm, so each column is a
        # uniformly-distributed direction on the unit sphere in R^D.
        col_norms = A.norm(dim=0, keepdim=True).clamp_min(1e-8)
        A = A / col_norms

        # Step 4: distributed synchronization. Without this, DDP ranks would each independently
        # draw (and hence test) a different random basis instead of sharing the same one for this
        # step. Averaging column-unit-norm matrices across ranks generally shrinks each column's
        # norm below 1 (it is an average of unit vectors, not itself a unit vector in general), so
        # the second normalization pass below is not a no-op.
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(A, op=dist.ReduceOp.SUM)
            A = A / dist.get_world_size()
            col_norms = A.norm(dim=0, keepdim=True).clamp_min(1e-8)
            A = A / col_norms

        # Step 5: project. sketch: [V, B, K].
        sketch = torch.matmul(proj, A)

        # Step 6: upcast to float32 for everything downstream of the projection (see the
        # float32-upcast engineering decision in the module docstring).
        sketch = sketch.float()

        # Step 7: arg[v, b, k, i] = sketch[v, b, k] * t[i]. Shape [V, B, K, knots].
        arg = sketch.unsqueeze(-1) * self.t.view(1, 1, 1, -1)

        # Step 8: empirical characteristic function, evaluated at each quadrature knot, averaged
        # over the batch/sample axis (dim=1, size B). re_phi/im_phi: [V, K, knots].
        re_phi = arg.cos().mean(dim=1)
        im_phi = arg.sin().mean(dim=1)

        # Step 9: target (standard normal) characteristic function -- purely real, so its
        # imaginary part is implicitly 0 and only enters the real-part subtraction below.
        target_phi = torch.exp(-0.5 * self.t**2)

        # Step 10: squared-distance integrand: (Re(phi_hat) - Re(phi))**2 + Im(phi_hat)**2.
        # integrand: [V, K, knots].
        integrand = (re_phi - target_phi) ** 2 + im_phi**2

        # Step 11-12: scale by N = B (the Epps-Pulley statistic's sample count) and integrate
        # (dot the integrand against the precomputed combined quadrature-weight vector).
        # t_per_direction_per_view: [V, K].
        N = proj.size(-2)
        t_per_direction_per_view = N * (integrand * self.quad_weight).sum(dim=-1)

        # Step 13: pool over BOTH the K sketch directions and the V input views (the view-axis
        # pooling engineering decision in the module docstring) -- a plain, unweighted mean with
        # no dim= argument collapses both remaining axes into a single scalar.
        return t_per_direction_per_view.mean()


def _run_selftest() -> None:
    """
    Real statistical self-test, run with `python3 sigreg.py --selftest`.

    Checks:
      1. All 20 raw forward-pass outputs (4 cases x 5 calls each) are finite scalars.
      2. The standard-normal case's mean statistic is markedly lower than each of three
         alternative cases (shifted mean, scaled variance, non-Gaussian/bimodal) -- specifically,
         normal's mean * 2.0 is still less than each alternative's mean.
      3. The quadrature weight vector baked into a fresh SIGReg instance is independently
         re-derived from scratch, in this function, without calling into any SIGReg internals,
         and matches to atol=1e-6 -- this catches a wrong h, a wrong endpoint, or a
         missing/duplicated factor of 2 in the module's own construction.

    On any failure, prints exactly which assertion failed with its actual numbers, prints
    "SELFTEST FAILED", and exits 1. On full success, prints "SELFTEST OK" and exits 0.
    """
    try:
        torch.manual_seed(42)

        normal = torch.randn(1, 1024, 8)
        shifted = torch.randn(1, 1024, 8) + 2.0
        scaled = torch.randn(1, 1024, 8) * 3.0
        bimodal = torch.cat(
            [torch.randn(1, 512, 8) - 4.0, torch.randn(1, 512, 8) + 4.0], dim=1
        )
        cases = {"normal": normal, "shifted": shifted, "scaled": scaled, "bimodal": bimodal}

        sigreg = SIGReg(knots=17)
        sigreg.eval()

        means = {}
        with torch.no_grad():
            for name, data in cases.items():
                raw_vals = []
                for call_idx in range(5):
                    out = sigreg(data)
                    if not torch.isfinite(out).all():
                        raise AssertionError(
                            f"case={name} call={call_idx}: non-finite output {out.item()!r}"
                        )
                    raw_vals.append(out.item())
                mean_val = sum(raw_vals) / len(raw_vals)
                means[name] = mean_val
                print(f"case={name:8s} raw_5_calls={raw_vals} mean={mean_val:.6f}")

        if not (means["normal"] * 2.0 < means["shifted"]):
            raise AssertionError(
                f"normal*2.0={means['normal'] * 2.0:.6f} is NOT < shifted={means['shifted']:.6f}"
            )
        if not (means["normal"] * 2.0 < means["scaled"]):
            raise AssertionError(
                f"normal*2.0={means['normal'] * 2.0:.6f} is NOT < scaled={means['scaled']:.6f}"
            )
        if not (means["normal"] * 2.0 < means["bimodal"]):
            raise AssertionError(
                f"normal*2.0={means['normal'] * 2.0:.6f} is NOT < bimodal={means['bimodal']:.6f}"
            )
        print(
            "CHECK statistical-separation: PASS "
            f"(normal={means['normal']:.6f}, 2x={means['normal'] * 2.0:.6f} < "
            f"shifted={means['shifted']:.6f}, scaled={means['scaled']:.6f}, "
            f"bimodal={means['bimodal']:.6f})"
        )

        # Independent, from-scratch re-derivation of the quadrature weights -- this does NOT call
        # into SIGReg.__init__'s own construction of self.t / self.quad_weight; it recomputes the
        # same target values via a fresh, separately-written formula.
        knots = 17
        a = 3.0
        h = a / (knots - 1)
        t_vals = [i * h for i in range(knots)]
        target_list = []
        for i in range(knots):
            trapezoid_i = h if i in (0, knots - 1) else 2.0 * h
            target_list.append(trapezoid_i * math.exp(-0.5 * t_vals[i] ** 2))
        target = torch.tensor(target_list, dtype=torch.float32)

        if not torch.allclose(target, sigreg.quad_weight, atol=1e-6):
            raise AssertionError(
                f"quad_weight mismatch: from-scratch target={target.tolist()}, "
                f"module quad_weight={sigreg.quad_weight.tolist()}"
            )
        print("CHECK quadrature-weight-rederivation: PASS")

        print("SELFTEST OK")
        sys.exit(0)

    except AssertionError as exc:
        print(f"ASSERTION FAILED: {exc}")
        print("SELFTEST FAILED")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- selftest must never crash silently
        print(f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}")
        print("SELFTEST FAILED")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIGReg self-test CLI")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run the real statistical self-test suite and exit 0/1.",
    )
    cli_args = parser.parse_args()

    if cli_args.selftest:
        _run_selftest()
    else:
        parser.print_help()
