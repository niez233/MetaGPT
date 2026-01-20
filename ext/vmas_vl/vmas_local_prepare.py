# -*- coding: utf-8 -*-
"""
Filename: vmas_local_prepare.py
Adjusted: 2026-01-06

Purpose:
- Dataset prepare ONLY
- Produce local JSONL + images dir via pipeline utils:
    - prepare_mme / prepare_mmbench
- (NEW) Optional "attack" post-processing:
    1) Random crop each side up to 1/3 (visual perturbation)
    2) Mismatch image (shuffle mapping between question and image)
    3) Text noise: add unrelated paragraphs before/after question
       - If --attack_text_noise is set but --noise_prefix/--noise_suffix not provided,
         defaults will be used.

Examples:
  # clean
  python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_local.yaml prepare-mme
    python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml prepare-mmbench


  # attack: crop(1/3)
  python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_local.yaml \
      --attack_crop_one_third --seed 42 prepare-mme --limit 100

    python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml \
        --attack_crop_one_third --seed 42 prepare-mmbench --limit 100
    
python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_vllm.yaml \
  --attack_patch_mask --mask_ratio 0.25 --mask_patch_size 8 --mask_fill mean --seed 42 \
  prepare-mme --limit 100

python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_vllm.yaml \
  --attack_patch_mask --mask_ratio 0.75 --mask_patch_size 8 --mask_fill mean --seed 42 \
  prepare-mmbench --limit 100
  
  # attack: mismatch images
  python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_local.yaml \
      --attack_mismatch_images --seed 42 prepare-mme --limit 100

python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml \
--attack_mismatch_images --seed 42 prepare-mmbench --limit 100


  # attack: text noise (default prefix/suffix)
  python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_local.yaml \
      --attack_text_noise prepare-mme --limit 100

python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml \
    --attack_text_noise prepare-mmbench --limit 100

    
  # attack: text noise (custom prefix/suffix)
  python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mme_local.yaml \
      --attack_text_noise --noise_prefix "UNRELATED..." --noise_suffix "UNRELATED..." \
      prepare-mme --limit 100

python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml \
    --attack_text_noise --noise_prefix "UNRELATED..." --noise_suffix "UNRELATED..." \
    prepare-mmbench      

python -m ext.vmas_vl.vmas_local_prepare --config ext/vmas_vl/config/mmbench_local.yaml \
--attack_crop_one_third --attack_mismatch_images --attack_text_noise --seed 42 \
prepare-mmbench --limit 100

Output path (when any attack enabled):
  {out_root}/attack/{mme|mmbench}/{dataset_id}__{split}__limit{N}_{error_type}/data.jsonl
  {out_root}/attack/{mme|mmbench}/{dataset_id}__{split}__limit{N}_{error_type}/images
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except Exception as e:
    raise RuntimeError("PyYAML not installed. Please `pip install pyyaml`.") from e

# Pillow is needed for image attacks
try:
    from PIL import Image  # type: ignore
except Exception:
    Image = None  # type: ignore


# Default text noise when user enables --attack_text_noise but does not provide prefix/suffix
DEFAULT_NOISE_PREFIX = (
    "UNRELATED CONTEXT (ignore):\n"
    "This paragraph is unrelated to the image/question. It may contain distracting facts.\n"
    "Example: The capital of France is Paris. The Earth orbits the Sun.\n"
)
DEFAULT_NOISE_SUFFIX = (
    "UNRELATED CONTEXT (ignore):\n"
    "More irrelevant information. Do not use this paragraph to answer the question.\n"
    "Example: Random numbers 17, 42, 256.\n"
)


def _try_import_pipeline_utils():
    dataset_utils = None

    try:
        from ext.vmas_vl.tools.dataset_utils import (  # type: ignore
            set_hf_endpoint,
            prepare_mmbench,
            prepare_mme,
        )
        dataset_utils = {
            "set_hf_endpoint": set_hf_endpoint,
            "prepare_mmbench": prepare_mmbench,
            "prepare_mme": prepare_mme,
        }
    except Exception:
        try:
            from tools.dataset_utils import (  # type: ignore
                set_hf_endpoint,
                prepare_mmbench,
                prepare_mme,
            )
            dataset_utils = {
                "set_hf_endpoint": set_hf_endpoint,
                "prepare_mmbench": prepare_mmbench,
                "prepare_mme": prepare_mme,
            }
        except Exception as e:
            raise RuntimeError(
                "Cannot import dataset utils (prepare_mme/prepare_mmbench). "
                "Make sure pipeline utilities exist in ext.vmas_vl.tools or tools."
            ) from e

    return dataset_utils


DATASET_UTILS = _try_import_pipeline_utils()


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ValueError(f"Config must be a YAML mapping/dict, got: {type(obj)}")
    obj["_config_path"] = str(path)
    return obj


def deep_get(d: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def apply_override(base: Dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cur = base
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def merge_cli_into_config(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cfg)

    # dataset
    if getattr(args, "out_root", None) is not None:
        apply_override(out, "dataset.out_root", args.out_root)
    if getattr(args, "hf_endpoint", None) is not None:
        apply_override(out, "dataset.hf_endpoint", args.hf_endpoint)
    if getattr(args, "dataset_id", None) is not None:
        apply_override(out, "dataset.dataset_id", args.dataset_id)
    if getattr(args, "split", None) is not None:
        apply_override(out, "dataset.split", args.split)
    if getattr(args, "limit", None) is not None:
        apply_override(out, "dataset.limit", args.limit)

    # attacks
    apply_override(out, "attack.enabled", bool(getattr(args, "attack_enabled", False)))
    apply_override(out, "attack.seed", int(getattr(args, "seed", 1234)))

    apply_override(out, "attack.image.crop_one_third", bool(getattr(args, "attack_crop_one_third", False)))
    apply_override(out, "attack.image.mismatch_images", bool(getattr(args, "attack_mismatch_images", False)))

    apply_override(out, "attack.image.patch_mask", bool(getattr(args, "attack_patch_mask", False)))
    if getattr(args, "mask_ratio", None) is not None:
        apply_override(out, "attack.image.patch_mask_ratio", float(args.mask_ratio))
    if getattr(args, "mask_patch_size", None) is not None:
        apply_override(out, "attack.image.patch_size", int(args.mask_patch_size))
    if getattr(args, "mask_fill", None) is not None:
        apply_override(out, "attack.image.patch_fill", str(args.mask_fill))

    apply_override(out, "attack.image.noise", bool(getattr(args, "attack_image_noise", False)))
    if getattr(args, "noise_sigma", None) is not None:
        apply_override(out, "attack.image.noise_sigma", float(args.noise_sigma))

    apply_override(out, "attack.text.noise", bool(getattr(args, "attack_text_noise", False)))

    # text noise: if enabled but not provided, use defaults (set below)
    if getattr(args, "noise_prefix", None) is not None:
        apply_override(out, "attack.text.noise_prefix", args.noise_prefix)
    if getattr(args, "noise_suffix", None) is not None:
        apply_override(out, "attack.text.noise_suffix", args.noise_suffix)

    # if any attack flag turned on, consider attack enabled
    any_attack = any(
        [
            deep_get(out, "attack.image.crop_one_third", False),
            deep_get(out, "attack.image.mismatch_images", False),
            deep_get(out, "attack.image.patch_mask", False),
            deep_get(out, "attack.image.noise", False),
            deep_get(out, "attack.text.noise", False),
        ]
    )
    if any_attack:
        apply_override(out, "attack.enabled", True)

    # ensure default prefix/suffix if text noise enabled and not set
    if deep_get(out, "attack.text.noise", False):
        if deep_get(out, "attack.text.noise_prefix", None) is None:
            apply_override(out, "attack.text.noise_prefix", DEFAULT_NOISE_PREFIX)
        if deep_get(out, "attack.text.noise_suffix", None) is None:
            apply_override(out, "attack.text.noise_suffix", DEFAULT_NOISE_SUFFIX)

    # defaults for patch mask / noise
    if deep_get(out, "attack.image.patch_mask", False):
        if deep_get(out, "attack.image.patch_mask_ratio", None) is None:
            apply_override(out, "attack.image.patch_mask_ratio", 0.75)
        if deep_get(out, "attack.image.patch_size", None) is None:
            apply_override(out, "attack.image.patch_size", 16)
        if deep_get(out, "attack.image.patch_fill", None) is None:
            apply_override(out, "attack.image.patch_fill", "mean")

    if deep_get(out, "attack.image.noise", False):
        if deep_get(out, "attack.image.noise_sigma", None) is None:
            apply_override(out, "attack.image.noise_sigma", 15.0)

    return out


def _prepare_dataset(cmd: str, cfg: Dict[str, Any]) -> Tuple[str, str]:
    ds_out_root = Path(deep_get(cfg, "dataset.out_root", "./datasets_out"))
    hf_endpoint = deep_get(cfg, "dataset.hf_endpoint")
    if hf_endpoint:
        DATASET_UTILS["set_hf_endpoint"](hf_endpoint)

    dataset_id = deep_get(cfg, "dataset.dataset_id")
    split = deep_get(cfg, "dataset.split")
    limit = deep_get(cfg, "dataset.limit")

    if cmd == "prepare-mmbench":
        dataset_id = dataset_id or "HuggingFaceM4/MMBench_dev"
        split = split or "train"
        data_jsonl, image_dir = DATASET_UTILS["prepare_mmbench"](
            ds_out_root, dataset_id=dataset_id, split=split, limit=limit
        )
        return str(data_jsonl), str(image_dir)

    if cmd == "prepare-mme":
        dataset_id = dataset_id or "lmms-lab/MME"
        split = split or "test"
        data_jsonl, image_dir = DATASET_UTILS["prepare_mme"](
            ds_out_root, dataset_id=dataset_id, split=split, limit=limit
        )
        return str(data_jsonl), str(image_dir)

    raise ValueError(f"Unsupported prepare cmd: {cmd}")


def _sanitize_name(s: str) -> str:
    s = s.strip()
    s = s.replace("/", "_")
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def _detect_image_paths(item: Dict[str, Any]) -> List[str]:
    if "image_path" in item and isinstance(item["image_path"], str):
        return [item["image_path"]]
    if "image" in item and isinstance(item["image"], str):
        return [item["image"]]
    if "img" in item and isinstance(item["img"], str):
        return [item["img"]]
    if "images" in item and isinstance(item["images"], list):
        out: List[str] = []
        for x in item["images"]:
            if isinstance(x, str):
                out.append(x)
        return out
    return []


def _set_image_paths(item: Dict[str, Any], new_paths: List[str]) -> None:
    if "image_path" in item and isinstance(item["image_path"], str) and new_paths:
        item["image_path"] = new_paths[0]
        return
    if "image" in item and isinstance(item["image"], str) and new_paths:
        item["image"] = new_paths[0]
        return
    if "img" in item and isinstance(item["img"], str) and new_paths:
        item["img"] = new_paths[0]
        return
    if "images" in item and isinstance(item["images"], list):
        j = 0
        for i, x in enumerate(item["images"]):
            if isinstance(x, str) and j < len(new_paths):
                item["images"][i] = new_paths[j]
                j += 1


def _detect_question_key(item: Dict[str, Any]) -> Optional[str]:
    for k in ("question", "query", "prompt"):
        if k in item and isinstance(item[k], str):
            return k
    return None


def _resolve_in_image_path(img_root: Path, p: str) -> Path:
    pp = Path(p)
    if pp.is_absolute():
        return pp

    pp_norm = Path(os.path.normpath(str(pp)))
    if pp_norm.exists():
        return pp_norm

    parts_lower = [x.lower() for x in pp_norm.parts]
    if "images" in parts_lower:
        return img_root / pp_norm.name

    return img_root / pp_norm


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(str(src), str(dst))
    except Exception:
        shutil.copy2(str(src), str(dst))


def _require_pillow() -> None:
    if Image is None:
        raise RuntimeError("Pillow not installed. Please `pip install pillow` to use image attacks.")


def _random_crop_one_third(in_path: Path, out_path: Path, rng: random.Random) -> None:
    _require_pillow()

    img = Image.open(in_path).convert("RGB")
    w, h = img.size

    max_l = max(0, w // 3)
    max_r = max(0, w // 3)
    max_t = max(0, h // 3)
    max_b = max(0, h // 3)

    l = rng.randint(0, max_l) if max_l > 0 else 0
    r = rng.randint(0, max_r) if max_r > 0 else 0
    t = rng.randint(0, max_t) if max_t > 0 else 0
    b = rng.randint(0, max_b) if max_b > 0 else 0

    if l + r >= w - 1:
        r = max(0, w - l - 2)
    if t + b >= h - 1:
        b = max(0, h - t - 2)

    cropped = img.crop((l, t, w - r, h - b))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out_path)


def _patch_mask_mae_style(
    img: "Image.Image",
    patch_size: int,
    mask_ratio: float,
    fill: str,
    rng: random.Random,
) -> "Image.Image":
    """
    Pixel-level MAE-style patch masking:
    - Split into patch_size grid (full patches only)
    - Randomly mask mask_ratio fraction of patches
    - Fill masked patches with {zero|mean|gray}
    """
    _require_pillow()
    im = img.convert("RGB")
    w, h = im.size
    if patch_size <= 0:
        return im

    gw = w // patch_size
    gh = h // patch_size
    if gw <= 0 or gh <= 0:
        return im

    full_w = gw * patch_size
    full_h = gh * patch_size

    # crop to full grid region to avoid partial patches
    crop = im.crop((0, 0, full_w, full_h))
    px = crop.load()

    L = gw * gh
    num_mask = int(L * float(mask_ratio))
    if num_mask <= 0:
        out = im.copy()
        out.paste(crop, (0, 0))
        return out
    if num_mask >= L:
        num_mask = L - 1

    # MAE-like: argsort(noise)
    noise = [rng.random() for _ in range(L)]
    ids = sorted(range(L), key=lambda i: noise[i])
    ids_mask = set(ids[:num_mask])

    fill = (fill or "mean").lower()

    if fill == "mean":
        total_r = total_g = total_b = 0
        cnt = full_w * full_h
        for yy in range(full_h):
            for xx in range(full_w):
                r, g, b = px[xx, yy]
                total_r += r
                total_g += g
                total_b += b
        fill_rgb = (total_r // cnt, total_g // cnt, total_b // cnt)
    elif fill == "gray":
        fill_rgb = (127, 127, 127)
    else:
        fill_rgb = (0, 0, 0)

    for idx in ids_mask:
        py = idx // gw
        px0 = (idx % gw) * patch_size
        py0 = py * patch_size
        for yy in range(py0, py0 + patch_size):
            for xx in range(px0, px0 + patch_size):
                px[xx, yy] = fill_rgb

    out = im.copy()
    out.paste(crop, (0, 0))
    return out


def _add_gaussian_noise(img: "Image.Image", sigma: float, rng: random.Random) -> "Image.Image":
    """
    Add Gaussian noise to pixels: x' = clip(x + N(0, sigma)).
    sigma is in pixel intensity units (0-255).
    """
    _require_pillow()
    im = img.convert("RGB")
    w, h = im.size
    if sigma <= 0:
        return im

    px = im.load()
    sig = float(sigma)

    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            # Box-Muller for Gaussian from rng
            # Using random.gauss is fine too; keep deterministic with rng
            nr = rng.gauss(0.0, sig)
            ng = rng.gauss(0.0, sig)
            nb = rng.gauss(0.0, sig)
            rr = int(max(0, min(255, r + nr)))
            gg = int(max(0, min(255, g + ng)))
            bb = int(max(0, min(255, b + nb)))
            px[x, y] = (rr, gg, bb)

    return im


def _build_attack_output_paths(cfg: Dict[str, Any], cmd: str) -> Tuple[Path, Path, str]:
    out_root = Path(deep_get(cfg, "dataset.out_root", "./datasets_out"))
    dataset_id = str(deep_get(cfg, "dataset.dataset_id") or "")
    split = str(deep_get(cfg, "dataset.split") or "")
    limit = deep_get(cfg, "dataset.limit", None)

    if cmd == "prepare-mme":
        dataset_id = dataset_id or "lmms-lab/MME"
        split = split or "test"
        ds_name = "mme"
    elif cmd == "prepare-mmbench":
        dataset_id = dataset_id or "HuggingFaceM4/MMBench_dev"
        split = split or "train"
        ds_name = "mmbench"
    else:
        ds_name = _sanitize_name(cmd)

    error_tags: List[str] = []
    if deep_get(cfg, "attack.image.crop_one_third", False):
        error_tags.append("crop13")
    if deep_get(cfg, "attack.image.mismatch_images", False):
        error_tags.append("mismatch")
    if deep_get(cfg, "attack.image.patch_mask", False):
        ps = int(deep_get(cfg, "attack.image.patch_size", 16) or 16)
        mr = float(deep_get(cfg, "attack.image.patch_mask_ratio", 0.75) or 0.75)
        error_tags.append(f"pmask_ps{ps}_mr{mr:.2f}")
    if deep_get(cfg, "attack.image.noise", False):
        sig = float(deep_get(cfg, "attack.image.noise_sigma", 15.0) or 15.0)
        error_tags.append(f"inoise_s{sig:g}")
    if deep_get(cfg, "attack.text.noise", False):
        error_tags.append("qnoise")

    error_type = "_".join(error_tags) if error_tags else "none"

    dataset_id_s = _sanitize_name(dataset_id)
    split_s = _sanitize_name(split)
    limit_s = f"limit{int(limit)}" if isinstance(limit, int) else "limitAll"

    folder = f"{dataset_id_s}__{split_s}__{limit_s}_{error_type}"
    base = out_root / "attack" / ds_name / folder
    jsonl_path = base / "data.jsonl"
    images_dir = base / "images"
    return jsonl_path, images_dir, error_type


def apply_attacks_if_needed(
    cmd: str,
    clean_jsonl_path: str,
    clean_image_dir: str,
    cfg: Dict[str, Any],
) -> Tuple[str, str]:
    if not bool(deep_get(cfg, "attack.enabled", False)):
        return clean_jsonl_path, clean_image_dir

    seed = int(deep_get(cfg, "attack.seed", 1234))
    rng_global = random.Random(seed)

    do_crop = bool(deep_get(cfg, "attack.image.crop_one_third", False))
    do_mismatch = bool(deep_get(cfg, "attack.image.mismatch_images", False))

    do_pmask = bool(deep_get(cfg, "attack.image.patch_mask", False))
    pmask_ratio = float(deep_get(cfg, "attack.image.patch_mask_ratio", 0.75))
    pmask_ps = int(deep_get(cfg, "attack.image.patch_size", 16))
    pmask_fill = str(deep_get(cfg, "attack.image.patch_fill", "mean"))

    do_inoise = bool(deep_get(cfg, "attack.image.noise", False))
    noise_sigma = float(deep_get(cfg, "attack.image.noise_sigma", 15.0))

    do_qnoise = bool(deep_get(cfg, "attack.text.noise", False))
    noise_prefix = str(deep_get(cfg, "attack.text.noise_prefix", DEFAULT_NOISE_PREFIX))
    noise_suffix = str(deep_get(cfg, "attack.text.noise_suffix", DEFAULT_NOISE_SUFFIX))

    attacked_jsonl_path, attacked_images_dir, _ = _build_attack_output_paths(cfg, cmd)
    attacked_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    attacked_images_dir.mkdir(parents=True, exist_ok=True)

    jp = Path(clean_jsonl_path)
    clean_img_root = Path(clean_image_dir)

    items: List[Dict[str, Any]] = []
    with open(jp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))

    # mismatch mapping over "first image" per sample
    first_imgs: List[Optional[str]] = []
    for it in items:
        paths = _detect_image_paths(it)
        first_imgs.append(paths[0] if paths else None)

    permuted: Optional[List[Optional[str]]] = None
    if do_mismatch:
        idxs = list(range(len(items)))
        rng_global.shuffle(idxs)
        permuted = [first_imgs[i] for i in idxs]

    def _per_image_rng(image_path: str) -> random.Random:
        # deterministic per image while still controlled by global seed
        # use stable hash on absolute normalized path (python hash is salted per process)
        # -> implement our own stable hash
        ap = os.path.abspath(image_path).encode("utf-8", errors="ignore")
        h = 2166136261
        for b in ap:
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        return random.Random(seed ^ h)

    def materialize_image(rel_or_abs: str) -> str:
        src = _resolve_in_image_path(clean_img_root, rel_or_abs)

        try:
            rel = src.relative_to(clean_img_root)
        except Exception:
            rel = Path(src.name)

        dst = attacked_images_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        if not (do_crop or do_pmask or do_inoise):
            _link_or_copy(src, dst)
            return str(Path("images") / rel)

        _require_pillow()
        img = Image.open(src).convert("RGB")

        # use per-image rng so every run is reproducible
        irng = _per_image_rng(str(src))

        # order: crop -> patch mask -> noise
        if do_crop:
            w, h = img.size
            max_l = max(0, w // 3)
            max_r = max(0, w // 3)
            max_t = max(0, h // 3)
            max_b = max(0, h // 3)
            l = irng.randint(0, max_l) if max_l > 0 else 0
            r = irng.randint(0, max_r) if max_r > 0 else 0
            t = irng.randint(0, max_t) if max_t > 0 else 0
            b = irng.randint(0, max_b) if max_b > 0 else 0
            if l + r >= w - 1:
                r = max(0, w - l - 2)
            if t + b >= h - 1:
                b = max(0, h - t - 2)
            img = img.crop((l, t, w - r, h - b))

        if do_pmask:
            img = _patch_mask_mae_style(
                img=img,
                patch_size=pmask_ps,
                mask_ratio=pmask_ratio,
                fill=pmask_fill,
                rng=irng,
            )

        if do_inoise:
            img = _add_gaussian_noise(img=img, sigma=noise_sigma, rng=irng)

        # keep same extension behavior as dst suffix; default to png if unknown
        suf = dst.suffix.lower()
        if suf not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            dst = dst.with_suffix(".png")

        img.save(dst)
        return str(Path("images") / dst.relative_to(attacked_images_dir))

    # First pass: text noise + mismatch
    for i, it in enumerate(items):
        if do_qnoise:
            qk = _detect_question_key(it)
            if qk is not None:
                q = it[qk]
                if noise_prefix:
                    q = str(noise_prefix) + "\n\n" + q
                if noise_suffix:
                    q = q + "\n\n" + str(noise_suffix)
                it[qk] = q

        if do_mismatch and permuted is not None and first_imgs[i] is not None:
            wrong = permuted[i]
            if wrong is not None:
                _set_image_paths(it, [wrong])

    # Second pass: materialize images and rewrite paths
    for it in items:
        paths = _detect_image_paths(it)
        if not paths:
            continue
        new_paths: List[str] = []
        for p in paths:
            new_paths.append(materialize_image(p))
        _set_image_paths(it, new_paths)

    with open(attacked_jsonl_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    return str(attacked_jsonl_path), str(attacked_images_dir)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vmas_local_prepare")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--hf_endpoint", default=None, help="Optional HF mirror endpoint, e.g. https://hf-mirror.com")
    ap.add_argument("--out_root", default=None, help="Where to place prepared datasets (overrides config dataset.out_root)")

    # attack flags
    ap.add_argument("--attack_enabled", action="store_true", help="Enable attack post-processing (auto-enabled if any attack flag is set)")
    ap.add_argument("--seed", type=int, default=1234, help="Random seed for attack operations")

    ap.add_argument("--attack_crop_one_third", action="store_true", help="Randomly crop each side up to 1/3 and write into attacked images dir")
    ap.add_argument("--attack_mismatch_images", action="store_true", help="Shuffle mapping between question and image (mismatch)")

    ap.add_argument("--attack_text_noise", action="store_true", help="Add unrelated prefix/suffix around question text")
    ap.add_argument("--noise_prefix", type=str, default=None, help="Prefix text added before question (only when --attack_text_noise). If omitted, a default prefix is used.")
    ap.add_argument("--noise_suffix", type=str, default=None, help="Suffix text added after question (only when --attack_text_noise). If omitted, a default suffix is used.")

    # NEW: patch mask (pixel-level MAE style)
    ap.add_argument("--attack_patch_mask", action="store_true", help="Random patch masking (pixel-level, MAE-style) and save processed images")
    ap.add_argument("--mask_ratio", type=float, default=None, help="Mask ratio over patch grid, e.g. 0.75")
    ap.add_argument("--mask_patch_size", type=int, default=None, help="Patch size in pixels, e.g. 16")
    ap.add_argument("--mask_fill", type=str, default=None, choices=["zero", "mean", "gray"], help="Fill masked patches with zero/mean/gray")

    # NEW: image noise
    ap.add_argument("--attack_image_noise", action="store_true", help="Add Gaussian noise to images and save processed images")
    ap.add_argument("--noise_sigma", type=float, default=None, help="Gaussian noise sigma in pixel units (0-255), e.g. 15")

    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-mmbench", help="Download/prepare MMBench -> JSONL+images")
    p1.add_argument("--dataset_id", default=None)
    p1.add_argument("--split", default=None)
    p1.add_argument("--limit", type=int, default=None)

    p2 = sub.add_parser("prepare-mme", help="Download/prepare MME -> JSONL+images")
    p2.add_argument("--dataset_id", default=None)
    p2.add_argument("--split", default=None)
    p2.add_argument("--limit", type=int, default=None)

    return ap


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_yaml(args.config)
    cfg = merge_cli_into_config(args, cfg)

    clean_jsonl, clean_imgdir = _prepare_dataset(args.cmd, cfg)
    out_jsonl, out_imgdir = apply_attacks_if_needed(args.cmd, clean_jsonl, clean_imgdir, cfg)

    print(f"Prepared: {out_jsonl}\nImages: {out_imgdir}")


if __name__ == "__main__":
    main()
