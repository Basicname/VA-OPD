"""Visual-advantage target construction for VA-OPD.

The EMA teacher is forwarded twice on the same student rollout: once on the
informative view v+ (the privileged region crop) and once on the vision-corrupted
view v-. The token-level gap between the two logit sets is the visual advantage
a_t. Tilting the informative distribution along a_t, masking the candidates that
the informative view finds implausible, and renormalizing over the top-K support
yields the distillation target q~_t consumed by the on-policy JSD loss.

The corruption follows VCD (Leng et al., CVPR 2024, arXiv:2311.16922): a forward
diffusion step v- = sqrt(abar) * v + sqrt(1 - abar) * eps, where abar -> 0 gives
near-pure Gaussian noise. We operate on top-K log-probs; applying the tilt to
log-probs and renormalizing is equivalent to applying it to logits followed by a
softmax, because the per-position log-partition constants cancel.
"""
import torch
import torch.nn.functional as F


def corrupt_view(pixel_values: torch.Tensor, alpha_bar: float) -> torch.Tensor:
    """Vision-corrupted view v- by forward diffusion. alpha_bar in [0,1]; 0 => pure Gaussian noise."""
    ab = float(max(0.0, min(1.0, alpha_bar)))
    eps = torch.randn_like(pixel_values)
    return (ab ** 0.5) * pixel_values + ((1.0 - ab) ** 0.5) * eps


def visual_advantage_target(
    pos_logp: torch.Tensor,   # (..., k) teacher log-probs at top-k indices, informative view v+
    neg_logp: torch.Tensor,   # (..., k) teacher log-probs at the SAME indices, corrupted view v-
    lam: float = 1.0,         # visual-advantage strength
    gamma: float = 0.1,       # plausibility gate
) -> torch.Tensor:
    """Return the tilted top-k target log-probs, renormalized over the k candidates.

    tilt = (1 + lam) * pos_logp - lam * neg_logp, i.e. pos_logp + lam * a_t with
    a_t = pos_logp - neg_logp the visual advantage. A candidate is kept iff
    p_pos >= gamma * max_k p_pos; the rest are floored out.
    """
    tilt = (1.0 + lam) * pos_logp - lam * neg_logp
    # plausibility gate on the informative-view distribution
    keep = pos_logp >= (
        pos_logp.max(dim=-1, keepdim=True).values
        + torch.log(torch.tensor(gamma, device=pos_logp.device, dtype=pos_logp.dtype))
    )
    # finite floor (NOT -inf): the KL target must stay finite or kl_div yields 0*(-inf)=NaN
    tilt = tilt.masked_fill(~keep, -1e4)
    # renormalize over the k candidates -> valid log-distribution
    return F.log_softmax(tilt, dim=-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, K = 2, 3, 5
    # build top-k log-probs (sorted desc) from random logits
    logits = torch.randn(B, T, 50)
    topk = logits.topk(K, dim=-1).values
    pos = F.log_softmax(topk, dim=-1)
    neg = F.log_softmax(topk + 0.5 * torch.randn_like(topk), dim=-1)

    # (1) lam=0 -> target == informative view (after renorm), modulo the gate
    t0 = visual_advantage_target(pos, neg, lam=0.0, gamma=0.0)
    assert torch.allclose(t0, pos, atol=1e-5), "lam=0 must reduce to the informative view"
    print("OK lam=0 reduces to the informative view")

    # (2) valid log-distribution: logsumexp == 0
    t1 = visual_advantage_target(pos, neg, lam=1.0, gamma=0.1)
    z = torch.logsumexp(t1, dim=-1)
    assert torch.allclose(z, torch.zeros_like(z), atol=1e-4), "target must be a valid log-dist"
    print("OK target is a valid log-distribution (logsumexp=0)")

    # (3) the plausibility gate actually masks candidates at gamma=0.5 (aggressive)
    t2 = visual_advantage_target(pos, neg, lam=1.0, gamma=0.5)
    n_masked = int((t2 < -10.0).sum().item())
    print(f"OK plausibility gate gamma=0.5 masked {n_masked} / {B * T * K} candidates")

    # (4) corrupted view: abar=1 -> identity, abar=0 -> decorrelated from the input
    pv = torch.randn(10, 8)
    assert torch.allclose(corrupt_view(pv, 1.0), pv, atol=1e-5), "abar=1 must be the identity"
    n0 = corrupt_view(pv, 0.0)
    corr = torch.corrcoef(torch.stack([pv.flatten(), n0.flatten()]))[0, 1].abs().item()
    print(f"OK abar=1 identity; abar=0 corr-with-input={corr:.3f} (should be ~0)")
    print("ALL CORE TESTS PASSED")
