"""Flux Progressive Locked-Noise Upscale, driven by a RES4LYF (ClownSampler) SAMPLER.

This is a Flux-oriented port of the idea in
ComfyUI-ZImageTurboProgressiveLockedUpscale (peterkickasspeter-civit), reworked so that
ALL sampling runs through a user-supplied comfy ``SAMPLER`` object via
``comfy.sample.sample_custom`` instead of the built-in KSampler path. Wire a RES4LYF
``ClownSampler`` (which returns a standard ``comfy.samplers.ksampler("rk_beta", ...)``
SAMPLER) into the ``sampler`` / ``refine_sampler`` inputs to drive the RES4LYF rk_beta
engine (eta, SDE noise modes, res_2m/res_3s, bongmath, guides, ...).

Core mechanics preserved from the original (all latent-shape based, model-agnostic):

  1. Progressive scale ladder      -> small upscales (<= max_step_scale) per stage.
  2. Locked noise (orthogonal)     -> the new-resolution noise keeps the previous stage's
                                      composition-bearing coarse modes EXACTLY, and only
                                      injects fresh high-frequency detail in the orthogonal
                                      complement. Statistically still N(0, I) at the new res.
  3. Pixel-space lifting           -> decode -> upscale (model/bicubic) -> re-encode.
  4. Sigma-sliced partial denoise  -> each stage runs only the schedule tail (tail_steps),
                                      so the model refines rather than redraws.
  5. Optional final refine stage   -> re-enters the schedule at refine_enter_sigma for a
                                      light, composition-preserving polish (toggle on/off).

The integrator is whatever SAMPLER you connect; the schedule comes from the named
scheduler (so RES4LYF's beta57 / our ays_kl / comfy schedulers all work).
"""

import logging

import torch
import torch.nn.functional as F

import comfy.samplers
import comfy.sample
import comfy.model_management
import comfy.utils
import latent_preview

LOGGER = logging.getLogger(__name__)


# -------------------------
# Stage schedule
# -------------------------

def _progressive_scales(total_scale: float, max_step: float):
    if total_scale <= 1.0:
        return [1.0]
    s = 1.0
    out = []
    while s < total_scale - 1e-6:
        s = min(s * max_step, total_scale)
        out.append(s)
    return out


def _round_latent_hw(h, w):
    h = max(2, (h // 2) * 2)
    w = max(2, (w // 2) * 2)
    return h, w


def _resize_image_bicubic(img_bhwc, target_h, target_w):
    x = img_bhwc.movedim(-1, 1)
    x = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    x = x.movedim(1, -1)
    return torch.clamp(x, 0.0, 1.0)


# -------------------------
# Pixel-space upscale model
# -------------------------

def _upscale_image_with_model(img_bhwc, upscale_model, target_h, target_w, device):
    upscale_model.to(device)
    try:
        in_img = img_bhwc.movedim(-1, 1).to(device)
        tile = 512
        overlap = 32
        oom = True
        while oom:
            try:
                steps = in_img.shape[0] * comfy.utils.get_tiled_scale_steps(
                    in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
                pbar = comfy.utils.ProgressBar(steps)
                s = comfy.utils.tiled_scale(
                    in_img, lambda a: upscale_model(a),
                    tile_x=tile, tile_y=tile, overlap=overlap,
                    upscale_amount=upscale_model.scale, pbar=pbar)
                oom = False
            except comfy.model_management.OOM_EXCEPTION:
                tile //= 2
                if tile < 128:
                    raise
    finally:
        upscale_model.to(comfy.model_management.vae_offload_device())

    if s.shape[2] != target_h or s.shape[3] != target_w:
        s = F.interpolate(s, size=(target_h, target_w), mode="bicubic", align_corners=False)
    s = s.movedim(1, -1)
    return torch.clamp(s, 0.0, 1.0)


# -----------------------------------------
# Orthogonal subspace locked noise
# (verbatim math from the original node;
#  it is purely latent-shape based)
# -----------------------------------------

_PARTITION_CACHE = {}


def _build_partition_map(low_n: int, high_n: int, device):
    key = (low_n, high_n, device.type)
    if key in _PARTITION_CACHE:
        return _PARTITION_CACHE[key]

    if high_n < low_n:
        raise ValueError(f"Partition requires high_n >= low_n, got {high_n} < {low_n}")

    base = high_n // low_n
    rem = high_n % low_n

    counts = torch.full((low_n,), base, dtype=torch.long, device=device)
    if rem > 0:
        counts[:rem] += 1

    map_hi_to_lo = torch.repeat_interleave(torch.arange(low_n, device=device), counts)
    inv_sqrt = (counts.float().rsqrt())[map_hi_to_lo]

    _PARTITION_CACHE[key] = (map_hi_to_lo, inv_sqrt, counts)
    return map_hi_to_lo, inv_sqrt, counts


def _reduce_height(x, map_h, inv_sqrt_h, low_h):
    b, c, hh, w = x.shape
    out = torch.zeros((b, c, low_h, w), device=x.device, dtype=x.dtype)
    weighted = x * inv_sqrt_h.view(1, 1, hh, 1)
    out.index_add_(2, map_h, weighted)
    return out


def _expand_height(coeff, map_h, inv_sqrt_h):
    hh = map_h.shape[0]
    return coeff.index_select(2, map_h) * inv_sqrt_h.view(1, 1, hh, 1)


def _reduce_width(x, map_w, inv_sqrt_w, low_w):
    b, c, h, ww = x.shape
    out = torch.zeros((b, c, h, low_w), device=x.device, dtype=x.dtype)
    weighted = x * inv_sqrt_w.view(1, 1, 1, ww)
    out.index_add_(3, map_w, weighted)
    return out


def _expand_width(coeff, map_w, inv_sqrt_w):
    ww = map_w.shape[0]
    return coeff.index_select(3, map_w) * inv_sqrt_w.view(1, 1, 1, ww)


def _project_to_coarse_subspace(x, low_h, low_w, high_h, high_w, device):
    map_h, inv_h, _ = _build_partition_map(low_h, high_h, device)
    map_w, inv_w, _ = _build_partition_map(low_w, high_w, device)
    tmp = _reduce_width(x, map_w, inv_w, low_w)
    coeff = _reduce_height(tmp, map_h, inv_h, low_h)
    recon = _expand_height(coeff, map_h, inv_h)
    recon = _expand_width(recon, map_w, inv_w)
    return recon


def _lift_noise(eps_prev, high_h, high_w):
    device = eps_prev.device
    low_h, low_w = eps_prev.shape[-2], eps_prev.shape[-1]
    map_h, inv_h, _ = _build_partition_map(low_h, high_h, device)
    map_w, inv_w, _ = _build_partition_map(low_w, high_w, device)
    out = _expand_height(eps_prev, map_h, inv_h)
    out = _expand_width(out, map_w, inv_w)
    return out


def _locked_noise_from_prev(eps_prev, target_shape, seed_new):
    device = eps_prev.device
    dtype = eps_prev.dtype
    b, c, h1, w1 = target_shape
    h0, w0 = eps_prev.shape[-2], eps_prev.shape[-1]

    g = torch.Generator(device=device)
    g.manual_seed(seed_new)
    eta = torch.randn((b, c, h1, w1), generator=g, device=device, dtype=dtype)

    proj = _project_to_coarse_subspace(eta, h0, w0, h1, w1, device)
    eta_perp = eta - proj
    lifted = _lift_noise(eps_prev, h1, w1)
    return lifted + eta_perp


# -------------------------
# Sigma schedule helpers
# -------------------------

def _full_sigmas(model, scheduler, steps):
    model_sampling = model.get_model_object("model_sampling")
    return comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps)


def _slice_sigmas_at_entry(sigmas, enter_sigma):
    """Return the descending-schedule tail starting at the first sigma <= enter_sigma."""
    if sigmas is None or len(sigmas) < 2:
        return sigmas, 0
    for i in range(len(sigmas) - 1):
        if float(sigmas[i].item()) <= enter_sigma:
            return sigmas[i:], i
    return sigmas, 0


def _run_sample_custom(model, latent, noise, cfg, sampler_obj, sigmas, positive, negative, seed):
    """Drive ANY comfy SAMPLER (e.g. RES4LYF rk_beta) with explicit sigmas."""
    device = comfy.model_management.get_torch_device()
    x0 = latent.to(device)
    eps = noise.to(device=device, dtype=x0.dtype)

    num_steps = max(1, len(sigmas) - 1)
    callback = latent_preview.prepare_callback(model, num_steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    return comfy.sample.sample_custom(
        model, eps, cfg, sampler_obj, sigmas,
        positive, negative, x0,
        noise_mask=None,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed,
    )


# -------------------------
# Node
# -------------------------

class FluxProgressiveLockedUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "latent": ("LATENT",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "sampler": ("SAMPLER", {
                    "tooltip": "Main SAMPLER (RES4LYF ClownSampler). Used for the UPSCALE stages, and as the "
                               "fallback for the base/refine stages if no dedicated sampler is wired."}),

                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 30.0, "step": 0.1,
                    "tooltip": "Keep 1.0 for guidance-distilled Flux (use a FluxGuidance node on conditioning)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),

                # ---- Stage 1: base generation (only runs when latent is empty) ----
                "base_steps": ("INT", {"default": 20, "min": 1, "max": 99,
                    "tooltip": "STAGE 1 (base generation, only if an EMPTY latent is fed). Full schedule length."}),
                "base_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "beta57",
                    "tooltip": "STAGE 1 scheduler for the from-noise base generation."}),

                # ---- Stage 2: progressive locked upscale ----
                "upscale_factor": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 24.0, "step": 0.25,
                    "tooltip": "STAGE 2. Total upscale. Number of internal stages = ceil(log(factor)/log(max_step_scale))."}),
                "max_step_scale": ("FLOAT", {"default": 1.6, "min": 1.1, "max": 6.0, "step": 0.05,
                    "tooltip": "STAGE 2. Max per-stage upscale ratio. Smaller = more, gentler stages."}),
                "upscale_steps": ("INT", {"default": 20, "min": 4, "max": 99,
                    "tooltip": "STAGE 2. Base schedule length; each stage runs only its tail."}),
                "upscale_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "beta57",
                    "tooltip": "STAGE 2 scheduler (beta57 / ays_kl / comfy schedulers all work)."}),
                "tail_steps_first_upscale": ("INT", {"default": 6, "min": 1, "max": 24,
                    "tooltip": "STAGE 2. Tail steps for the first (smallest) upscale. More = stronger refine."}),
                "tail_steps_last_upscale": ("INT", {"default": 3, "min": 1, "max": 24,
                    "tooltip": "STAGE 2. Tail steps for the last (largest) upscale. Fewer = lighter touch."}),

                # ---- Stage 3: refine ----
                "enable_refine": ("BOOLEAN", {"default": True,
                    "tooltip": "STAGE 3 on/off. When off, the node returns the upscale result directly."}),
                "refine_steps": ("INT", {"default": 20, "min": 1, "max": 99,
                    "tooltip": "STAGE 3 schedule length. Executed steps depend on refine_enter_sigma."}),
                "refine_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "beta57",
                    "tooltip": "STAGE 3 scheduler."}),
                "refine_enter_sigma": ("FLOAT", {"default": 0.60, "min": 0.01, "max": 15.0, "step": 0.05,
                    "tooltip": "STAGE 3. Enter the schedule at this sigma. Lower = less denoise = more preservation. "
                               "Retune for Flux's flow sigmas (often higher than the Z-Image default)."}),
            },
            "optional": {
                "base_sampler": ("SAMPLER", {
                    "tooltip": "STAGE 1 sampler override. If unconnected, the main 'sampler' is used."}),
                "refine_sampler": ("SAMPLER", {
                    "tooltip": "STAGE 3 sampler override. If unconnected, the main 'sampler' is used."}),
                "upscale_model": ("UPSCALE_MODEL", {
                    "tooltip": "STAGE 2. Pixel-space upscaler (e.g. RealESRGAN) used between stages instead of bicubic."}),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "INT")
    RETURN_NAMES = ("latent", "image", "seed")
    FUNCTION = "process"
    CATEGORY = "upscale"

    def process(self, model, latent, positive, negative, vae, sampler, cfg, seed,
                base_steps, base_scheduler,
                upscale_factor, max_step_scale, upscale_steps, upscale_scheduler,
                tail_steps_first_upscale, tail_steps_last_upscale,
                enable_refine, refine_steps, refine_scheduler, refine_enter_sigma,
                base_sampler=None, refine_sampler=None, upscale_model=None):

        device = comfy.model_management.get_torch_device()

        # Per-stage sampler resolution (fall back to the main sampler).
        base_sampler = base_sampler if base_sampler is not None else sampler
        refine_sampler = refine_sampler if refine_sampler is not None else sampler

        x = latent["samples"].to(device)
        b, c, h0, w0 = x.shape

        empty = (x.abs().mean() < 1e-4) and (x.std() < 1e-4)

        g0 = torch.Generator(device=device)
        g0.manual_seed(seed)
        eps = torch.randn(x.shape, generator=g0, device=device, dtype=x.dtype)

        # ---- STAGE 1: base generation (empty latent only) ----
        if empty:
            base_sigmas = _full_sigmas(model, base_scheduler, base_steps)
            x = _run_sample_custom(model, x, eps, cfg, base_sampler, base_sigmas,
                                   positive, negative, seed=seed)

        # ---- STAGE 2: progressive locked upscale ----
        up_sigmas = _full_sigmas(model, upscale_scheduler, upscale_steps)
        scales = _progressive_scales(upscale_factor, max_step_scale)
        n_up = len(scales)

        for i, s in enumerate(scales):
            ht = int(round(h0 * s))
            wt = int(round(w0 * s))
            ht, wt = _round_latent_hw(ht, wt)

            # Lift content through pixel space.
            img = vae.decode(x.to("cpu"))
            if upscale_model is not None:
                img = _upscale_image_with_model(img, upscale_model, ht * 8, wt * 8, device)
            else:
                img = _resize_image_bicubic(img, ht * 8, wt * 8)
            x = vae.encode(img[:, :, :, :3]).to(device)

            # Lock noise to the new resolution (preserve composition, add HF detail).
            stage_seed_new = seed + 10007 * (i + 1)
            eps = _locked_noise_from_prev(eps, (b, c, ht, wt), stage_seed_new)

            # Tail-step ramp: more refine early, lighter late.
            if n_up <= 1:
                tail = max(1, min(upscale_steps, tail_steps_first_upscale))
            else:
                t = i / (n_up - 1)
                tail_f = tail_steps_first_upscale + (tail_steps_last_upscale - tail_steps_first_upscale) * t
                tail = max(1, min(upscale_steps, int(round(tail_f))))

            start_step = max(0, upscale_steps - tail)
            stage_sigmas = up_sigmas[start_step:]
            if len(stage_sigmas) < 2:
                stage_sigmas = up_sigmas[-2:]

            x = _run_sample_custom(model, x, eps, cfg, sampler, stage_sigmas,
                                   positive, negative, seed=seed + 20011 * (i + 1))

        # ---- STAGE 3: refine (optional) ----
        if enable_refine:
            refine_seed = seed + 99991
            full_sigmas = _full_sigmas(model, refine_scheduler, refine_steps)
            if full_sigmas is not None and len(full_sigmas) >= 2:
                sliced_sigmas, _ = _slice_sigmas_at_entry(full_sigmas, refine_enter_sigma)
                if sliced_sigmas is not None and len(sliced_sigmas) >= 2:
                    g_ref = torch.Generator(device=device)
                    g_ref.manual_seed(refine_seed)
                    refine_noise = torch.randn(x.shape, generator=g_ref, device=device, dtype=x.dtype)
                    x = _run_sample_custom(model, x, refine_noise, cfg, refine_sampler,
                                           sliced_sigmas, positive, negative, seed=refine_seed)

        out_latent = {"samples": x.to("cpu")}
        out_img = vae.decode(out_latent["samples"])
        return (out_latent, out_img, seed)


NODE_CLASS_MAPPINGS = {
    "FluxProgressiveLockedUpscale": FluxProgressiveLockedUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FluxProgressiveLockedUpscale": "Flux: Locked Progressive Upscale 3-Stage (RES4LYF)",
}
