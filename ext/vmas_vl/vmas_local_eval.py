# -*- coding: utf-8 -*-
"""
Filename: vmas_local_eval.py
Adjusted: 2026-01-13

Purpose:
- Support BOTH:
  1) vLLM(OpenAI-compatible) backend
  2) Local transformers(HF) backend for vision-language models (e.g., Qwen3-VL-*)
- MetaGPT-based chain MAS: Observer -> Reasoner -> Verifier (+ optional retry)
- IMPORTANT: eval will NOT call prepare_* anymore.
  It reads prepared dataset from:
    - --data_jsonl (highest priority), or
    - --prepared_dir (contains data.jsonl + images/), or
    - auto-resolve under dataset.out_root based on dataset_id/split/limit.

PATCH (2026-01-12):
- Fix answer mapping issues for MMBench dict choices:
  - choice_extractor_rule_based / choice_extractor_llm_* now support dict choices {"A": "..."}.
  - mapping letters derive from real keys rather than len(dict) iteration over keys only.

PATCH (2026-01-13):
- Add Local HF backend:
  - agents.<name>.backend: "hf" (or "vllm")
  - agents.<name>.model_path (or model as fallback)
  - device / torch_dtype / trust_remote_code / top_p / json_only_hint
- Build backend per-agent via build_backend().

NEW (2026-01-13b):
- Add chained observer top-k control:
  - CLI: --observer_topk
  - YAML: generation.observer_topk

NEW (2026-01-13c) [THIS PATCH]:
- Dual dataset images (clean + attack) and per-agent routing:
  - CLI:
      --attack_prepared_dir /path/to/attack_prepared_dir
      --image_route '{"Observer.Perception":"attack","Observer":"clean","Reasoner":"clean","Verifier":"clean"}'
  - For each sample:
      clean image = data["image"]
      attack image = attack_prepared_dir/images/<basename(clean)>
    fallback: if not exists -> use clean
  - Pass to MetaGPT runner:
      image_path_attack, image_route
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

try:
    import yaml  # type: ignore
except Exception as e:
    raise RuntimeError("PyYAML not installed. Please `pip install pyyaml`.") from e


def _try_import_pipeline_utils():
    dataset_utils = None
    resume_utils = None
    logging_utils = None

    # dataset_utils
    try:
        from ext.vmas_vl.tools.dataset_utils import (  # type: ignore
            set_hf_endpoint,
            load_local_dataset,
        )
        dataset_utils = {
            "set_hf_endpoint": set_hf_endpoint,
            "load_local_dataset": load_local_dataset,
        }
    except Exception:
        try:
            from tools.dataset_utils import (  # type: ignore
                set_hf_endpoint,
                load_local_dataset,
            )
            dataset_utils = {
                "set_hf_endpoint": set_hf_endpoint,
                "load_local_dataset": load_local_dataset,
            }
        except Exception as e:
            raise RuntimeError(
                "Cannot import dataset utils (load_local_dataset). "
                "Make sure pipeline utilities exist in ext.vmas_vl.tools or tools."
            ) from e

    # resume_utils
    try:
        from ext.vmas_vl.tools.resume_utils import (  # type: ignore
            resolve_resume_dir,
            load_resume_state,
            save_resume_state,
            prepare_examples,
            filter_pending,
            ResumeState,
        )
        resume_utils = {
            "resolve_resume_dir": resolve_resume_dir,
            "load_resume_state": load_resume_state,
            "save_resume_state": save_resume_state,
            "prepare_examples": prepare_examples,
            "filter_pending": filter_pending,
            "ResumeState": ResumeState,
        }
    except Exception:
        try:
            from tools.resume_utils import (  # type: ignore
                resolve_resume_dir,
                load_resume_state,
                save_resume_state,
                prepare_examples,
                filter_pending,
                ResumeState,
            )
            resume_utils = {
                "resolve_resume_dir": resolve_resume_dir,
                "load_resume_state": load_resume_state,
                "save_resume_state": save_resume_state,
                "prepare_examples": prepare_examples,
                "filter_pending": filter_pending,
                "ResumeState": ResumeState,
            }
        except Exception as e:
            raise RuntimeError(
                "Cannot import resume utils (prepare_examples/resume state). "
                "Make sure pipeline utilities exist in ext.vmas_vl.tools or tools."
            ) from e

    # logging_utils (optional)
    try:
        from ext.vmas_vl.common.logging_utils import (  # type: ignore
            setup_run_logging,
            log_run_config,
            log_example_start,
            log_example_result,
            log_example_error,
            log_run_summary,
        )
        logging_utils = {
            "setup_run_logging": setup_run_logging,
            "log_run_config": log_run_config,
            "log_example_start": log_example_start,
            "log_example_result": log_example_result,
            "log_example_error": log_example_error,
            "log_run_summary": log_run_summary,
            "available": True,
        }
    except Exception:
        try:
            from common.logging_utils import (  # type: ignore
                setup_run_logging,
                log_run_config,
                log_example_start,
                log_example_result,
                log_example_error,
                log_run_summary,
            )
            logging_utils = {
                "setup_run_logging": setup_run_logging,
                "log_run_config": log_run_config,
                "log_example_start": log_example_start,
                "log_example_result": log_example_result,
                "log_example_error": log_example_error,
                "log_run_summary": log_run_summary,
                "available": True,
            }
        except Exception:
            logging_utils = {"available": False}

    return dataset_utils, resume_utils, logging_utils


DATASET_UTILS, RESUME_UTILS, LOGGING_UTILS = _try_import_pipeline_utils()


# ============================================================
# YAML loader (safe)
# ============================================================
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

    # output
    if getattr(args, "output_dir_prefix", None) is not None:
        apply_override(out, "output.dir_prefix", args.output_dir_prefix)
    if getattr(args, "run_name", None) is not None:
        apply_override(out, "output.run_name", args.run_name)

    # generation
    if getattr(args, "max_tokens", None) is not None:
        apply_override(out, "generation.max_tokens", args.max_tokens)
    if getattr(args, "temperature", None) is not None:
        apply_override(out, "generation.temperature", args.temperature)
    if getattr(args, "no_retry", None) is True:
        apply_override(out, "generation.no_retry", True)
    if getattr(args, "retry_accept_policy", None) is not None:
        apply_override(out, "generation.retry_accept_policy", args.retry_accept_policy)

    # observer switch
    if getattr(args, "no_observer", None) is True:
        apply_override(out, "generation.use_observer", False)
    if getattr(args, "use_observer", None) is True:
        apply_override(out, "generation.use_observer", True)

    # NEW: chained observer top-k
    if getattr(args, "observer_topk", None) is not None:
        apply_override(out, "generation.observer_topk", int(args.observer_topk))

    # mmbench choice extractor
    if getattr(args, "no_choice_extractor", None) is True:
        apply_override(out, "mmbench.use_choice_extractor", False)
    if getattr(args, "choice_extractor_mode", None) is not None:
        apply_override(out, "mmbench.choice_extractor_mode", args.choice_extractor_mode)

    return out


# ============================================================
# JSONL helpers
# ============================================================
def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_jsonl_line(f, rec: Dict[str, Any]) -> None:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def b64_image_data_url(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = "image/jpeg"
    if ext == "png":
        mime = "image/png"
    elif ext == "webp":
        mime = "image/webp"
    elif ext in ("jpg", "jpeg"):
        mime = "image/jpeg"

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# ============================================================
# Prepared dataset resolver (NO prepare call)
# ============================================================
def _safe_dataset_id(s: str) -> str:
    return (s or "").replace("/", "_").replace(":", "_").replace(" ", "_")


def resolve_prepared_paths(
    cmd: str,
    cfg: Dict[str, Any],
    data_jsonl_arg: Optional[str],
    prepared_dir_arg: Optional[str],
) -> Tuple[Path, Optional[Path]]:
    """
    Resolve prepared dataset paths without calling prepare_*.
    Return: (data_jsonl_path, prepared_dir_path_or_None)
    """
    # 1) explicit JSONL
    if data_jsonl_arg:
        p = Path(data_jsonl_arg)
        if not p.exists():
            raise FileNotFoundError(f"--data_jsonl not found: {p}")
        return p, p.parent

    # 2) explicit prepared dir
    if prepared_dir_arg:
        d = Path(prepared_dir_arg)
        jp = d / "data.jsonl"
        if not jp.exists():
            raise FileNotFoundError(f"--prepared_dir has no data.jsonl: {jp}")
        return jp, d

    # 3) auto-resolve by config under out_root
    ds_out_root = Path(deep_get(cfg, "dataset.out_root", "./datasets_out"))
    dataset_id = deep_get(cfg, "dataset.dataset_id")
    split = deep_get(cfg, "dataset.split")
    limit = deep_get(cfg, "dataset.limit")

    if cmd == "eval-mme":
        dataset_id = dataset_id or "lmms-lab/MME"
        split = split or "test"
        kind = "mme"
    elif cmd == "eval-mmbench":
        dataset_id = dataset_id or "HuggingFaceM4/MMBench_dev"
        split = split or "train"
        kind = "mmbench"
    else:
        raise ValueError(f"Unsupported cmd for resolve_prepared_paths: {cmd}")

    base = ds_out_root / kind
    if not base.exists():
        raise FileNotFoundError(
            f"Prepared dataset root not found: {base}\n"
            f"Please run prepare first or pass --data_jsonl/--prepared_dir."
        )

    safe_id = _safe_dataset_id(str(dataset_id))
    if limit is not None:
        pattern = f"{safe_id}__{split}__limit{int(limit)}"
        cands = list(base.glob(pattern))
    else:
        cands = list(base.glob(f"{safe_id}__{split}__limit*"))
        if not cands:
            cands = list(base.glob(f"{safe_id}__{split}__*"))
        if not cands:
            cands = list(base.glob(f"{safe_id}__{split}*"))

    if not cands:
        raise FileNotFoundError(
            "Cannot find prepared dataset directory.\n"
            f"Looked under: {base}\n"
            f"dataset_id={dataset_id} split={split} limit={limit}\n"
            "Please run prepare first, or pass --data_jsonl/--prepared_dir."
        )

    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    chosen = cands[0]
    jp = chosen / "data.jsonl"
    if not jp.exists():
        raise FileNotFoundError(
            f"Found candidate dir but missing data.jsonl: {jp}\nCandidates: {[str(x) for x in cands[:5]]}"
        )
    return jp, chosen


def _normalize_image_paths_in_examples(examples: List[Dict[str, Any]], data_jsonl_path: Path) -> None:
    root = data_jsonl_path.parent
    img_dir = root / "images"

    for ex in examples:
        img = ex.get("image")
        if not img or not isinstance(img, str):
            continue

        p = Path(img)
        if p.is_absolute() and p.exists():
            continue
        if p.exists():
            continue

        p2 = root / img
        if p2.exists():
            ex["image"] = str(p2)
            continue

        p3 = img_dir / Path(img).name
        if p3.exists():
            ex["image"] = str(p3)
            continue


# ============================================================
# Backend interfaces: vLLM + HF(local)
# ============================================================
@dataclass
class VLLMOpenAIBackendConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: int = 300


class VLLMOpenAIBackend:
    def __init__(self, cfg: VLLMOpenAIBackendConfig):
        self.cfg = cfg
        self.base_url = cfg.base_url.rstrip("/")
        self.api_key = cfg.api_key
        self.model = cfg.model

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        import urllib.request
        import urllib.error

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTPError {e.code} from {url}: {raw}") from e

    def generate(self, image_path: str, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
        url = f"{self.base_url}/chat/completions"
        image_url = b64_image_data_url(image_path)

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        }

        out = self._post_json(url, payload)
        try:
            return (out["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            return json.dumps(out, ensure_ascii=False)


# ----- Local HF backend (optional deps) -----
try:
    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from transformers import AutoProcessor  # type: ignore
    _HAS_HF_RUNTIME = True
except Exception:
    torch = None  # type: ignore
    Image = None  # type: ignore
    AutoProcessor = None  # type: ignore
    _HAS_HF_RUNTIME = False


@dataclass
class HFLocalBackendConfig:
    model_path: str
    device: Optional[str] = None
    torch_dtype: str = "auto"
    trust_remote_code: bool = True
    top_p: float = 0.9
    json_only_hint: bool = True


_HF_MODEL_CACHE: Dict[Tuple[str, str, str, bool], Tuple[Any, Any]] = {}


def _pick_device(requested: Optional[str]) -> str:
    if requested:
        return str(requested)
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_torch_dtype(device: str, dtype: str):
    if torch is None:
        return None
    dt = (dtype or "auto").lower()
    if dt == "auto":
        if device in ("cuda", "mps"):
            return torch.float16
        return torch.float32
    if dt in ("fp16", "float16", "half"):
        return torch.float16
    if dt in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dt in ("fp32", "float32", "float"):
        return torch.float32
    return torch.float16


def _generic_json_only_hint() -> str:
    return (
        "\n\nIMPORTANT:\n"
        "- Return ONLY a valid JSON object.\n"
        "- No Markdown, no code fences, no extra commentary.\n"
        "- Do not repeat the prompt.\n"
    )


def _postprocess_text(decoded: str) -> str:
    t = (decoded or "").strip()
    seps = [
        "<|assistant|>",
        "\nassistant\n",
        "\nAssistant:\n",
        "\nASSISTANT:\n",
        "assistant:",
        "Assistant:",
    ]
    for sep in seps:
        if sep in t:
            t = t.split(sep)[-1].strip()
    return t


class HFLocalBackend:
    def __init__(self, cfg: HFLocalBackendConfig):
        if not _HAS_HF_RUNTIME:
            raise RuntimeError(
                "HF local backend requires torch, transformers, pillow, accelerate. "
                "Please install: pip install torch transformers pillow accelerate"
            )
        assert torch is not None
        assert AutoProcessor is not None
        assert Image is not None

        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        self.torch_dtype = _pick_torch_dtype(self.device, cfg.torch_dtype)

        cache_key = (cfg.model_path, self.device, str(cfg.torch_dtype), bool(cfg.trust_remote_code))
        if cache_key in _HF_MODEL_CACHE:
            self.model, self.processor = _HF_MODEL_CACHE[cache_key]
            return

        processor = AutoProcessor.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)

        model = None
        last_err = None
        try:
            from transformers import AutoModelForVision2Seq  # type: ignore
            model = AutoModelForVision2Seq.from_pretrained(
                cfg.model_path,
                trust_remote_code=cfg.trust_remote_code,
                torch_dtype=self.torch_dtype,
                device_map="auto" if self.device in ("cuda", "mps") else None,
            )
        except Exception as e:
            last_err = e
            model = None

        if model is None:
            try:
                from transformers import AutoModelForCausalLM  # type: ignore
                model = AutoModelForCausalLM.from_pretrained(
                    cfg.model_path,
                    trust_remote_code=cfg.trust_remote_code,
                    torch_dtype=self.torch_dtype,
                    device_map="auto" if self.device in ("cuda", "mps") else None,
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load local model from {cfg.model_path}. "
                    f"Vision2Seq error: {repr(last_err)}; CausalLM error: {repr(e)}"
                )

        if self.device == "cpu":
            model.to("cpu")

        model.eval()
        self.model = model
        self.processor = processor
        _HF_MODEL_CACHE[cache_key] = (self.model, self.processor)

    def _build_inputs(self, image_path: str, prompt: str):
        assert Image is not None
        img = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        if hasattr(self.processor, "apply_chat_template"):
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(
                text=[text],
                images=[img],
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                text=[prompt],
                images=[img],
                return_tensors="pt",
            )
        return inputs

    def _to_device(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        dev = getattr(self.model, "device", None)
        if dev is None:
            return inputs
        out = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                out[k] = v.to(dev)
            else:
                out[k] = v
        return out

    def generate(self, image_path: str, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
        assert torch is not None

        p = prompt
        if self.cfg.json_only_hint:
            p = p + _generic_json_only_hint()

        with torch.inference_mode():
            inputs = self._build_inputs(image_path=image_path, prompt=p)
            inputs = self._to_device(inputs)

            do_sample = float(temperature) > 1e-6
            gen_kwargs = dict(
                max_new_tokens=int(max_tokens),
                do_sample=do_sample,
                temperature=float(temperature) if do_sample else None,
                top_p=float(self.cfg.top_p),
            )

            out_ids = self.model.generate(**inputs, **gen_kwargs)
            decoded = self.processor.batch_decode(out_ids, skip_special_tokens=True)[0]
            out_text = _postprocess_text(decoded)

        return (out_text or "").strip()


BackendLike = Union[VLLMOpenAIBackend, HFLocalBackend]


def _agent_cfg(cfg: Dict[str, Any], agent_name: str) -> Dict[str, Any]:
    agents = cfg.get("agents") or {}
    if isinstance(agents, dict) and isinstance(agents.get(agent_name), dict):
        return agents[agent_name]
    backend = cfg.get("backend") or {}
    if isinstance(backend, dict) and backend:
        return backend
    raise ValueError(
        f"Missing backend config. Need either `agents.{agent_name}` or top-level `backend` in YAML."
    )


def build_backend(cfg: Dict[str, Any], agent_name: str) -> BackendLike:
    bc = _agent_cfg(cfg, agent_name)
    backend_type = str(bc.get("backend", "vllm")).strip().lower()

    if backend_type in ("hf", "local", "transformers"):
        model_path = bc.get("model_path") or bc.get("model")
        if not model_path:
            raise ValueError(f"HF backend needs model_path (or model) for agent={agent_name}. Got: {bc}")
        return HFLocalBackend(
            HFLocalBackendConfig(
                model_path=str(model_path),
                device=bc.get("device"),
                torch_dtype=str(bc.get("torch_dtype", bc.get("dtype", "auto"))),
                trust_remote_code=bool(bc.get("trust_remote_code", True)),
                top_p=float(bc.get("top_p", 0.9)),
                json_only_hint=bool(bc.get("json_only_hint", True)),
            )
        )

    if backend_type in ("vllm", "openai"):
        base_url = bc.get("base_url")
        api_key = bc.get("api_key", "EMPTY")
        model = bc.get("model")
        timeout_s = int(bc.get("timeout_s", 300))
        if not (base_url and model):
            raise ValueError(
                f"Invalid vLLM backend config for agent={agent_name}. Need base_url + model. Got: {bc}"
            )
        return VLLMOpenAIBackend(
            VLLMOpenAIBackendConfig(
                base_url=str(base_url),
                api_key=str(api_key),
                model=str(model),
                timeout_s=timeout_s,
            )
        )

    raise ValueError(f"Unknown backend type for agent={agent_name}: {backend_type}. Expect vllm|hf")


# ============================================================
# Scoring
# ============================================================
def _norm_text(s: str) -> str:
    return (s or "").strip()


def _norm_yesno(s: str) -> Optional[str]:
    t = (s or "").strip().lower()
    if t in ("yes", "y", "true", "1"):
        return "yes"
    if t in ("no", "n", "false", "0"):
        return "no"
    return None


def score_sample(pred: str, gt: str, is_multiple_choice: bool) -> bool:
    pred_t = _norm_text(pred)
    gt_t = _norm_text(gt)

    if is_multiple_choice:
        return pred_t.strip().upper() == gt_t.strip().upper()

    gt_yn = _norm_yesno(gt_t)
    if gt_yn is not None:
        pred_yn = _norm_yesno(pred_t)
        return pred_yn == gt_yn

    return pred_t.strip().lower() == gt_t.strip().lower()


# ============================================================
# Verifier parsing + round1 extraction
# ============================================================
def verifier_is_correct(ver_obj: Any) -> Optional[bool]:
    if ver_obj is None:
        return None

    if isinstance(ver_obj, dict):
        if "is_correct" in ver_obj:
            try:
                return bool(ver_obj["is_correct"])
            except Exception:
                pass
        verdict = ver_obj.get("verdict", None)
    else:
        verdict = getattr(ver_obj, "verdict", None)

    if verdict is None:
        return None

    s = str(verdict).strip().lower()
    if s in ("correct", "right", "true", "yes", "pass", "ok", "passed"):
        return True
    if s in ("incorrect", "wrong", "false", "no", "fail", "ng", "failed"):
        return False
    return None


def extract_round1_from_trace(trace: Any) -> Tuple[Optional[str], Optional[Any]]:
    if not isinstance(trace, dict):
        return None, None

    rounds = trace.get("rounds")
    if isinstance(rounds, list) and rounds:
        r0 = rounds[0] if isinstance(rounds[0], dict) else None
        if isinstance(r0, dict):
            cand0 = r0.get("candidate") or r0.get("cand") or {}
            ver0 = r0.get("verifier") or r0.get("ver") or None

            pred0 = None
            if isinstance(cand0, dict):
                pred0 = cand0.get("final") or cand0.get("pred_final") or cand0.get("answer")
            return (str(pred0) if pred0 is not None else None), ver0

    attempts = trace.get("attempts")
    if isinstance(attempts, list) and attempts:
        a0 = attempts[0] if isinstance(attempts[0], dict) else None
        if isinstance(a0, dict):
            cand0 = a0.get("candidate") or a0.get("cand") or {}
            ver0 = a0.get("verifier") or a0.get("ver") or None
            pred0 = None
            if isinstance(cand0, dict):
                pred0 = cand0.get("final") or cand0.get("pred_final") or cand0.get("answer")
            return (str(pred0) if pred0 is not None else None), ver0

    return None, None


# ============================================================
# Choice extractor (MMBench)
# ============================================================
ChoicesType = Union[Dict[str, Any], List[Any], Tuple[Any, ...]]


def _normalize_choices_for_eval(choices: Any) -> Tuple[List[str], List[str]]:
    if not choices:
        return [], []
    if isinstance(choices, dict):
        keys = [str(k).strip() for k in choices.keys()]
        keys_sorted = sorted(keys, key=lambda x: (len(x), x))
        return keys_sorted, [str(choices[k]) for k in keys_sorted]
    seq = list(choices)
    letters = [chr(ord("A") + i) for i in range(len(seq))]
    return letters, [str(x) for x in seq]


def choice_extractor_rule_based(pred: str, choices: Any) -> Optional[str]:
    if not pred or not choices:
        return None

    valid_letters, _ = _normalize_choices_for_eval(choices)
    if not valid_letters:
        return None

    text = pred.strip().upper()

    if text in valid_letters:
        return text

    for L in valid_letters:
        if f"({L})" in text:
            return L
    for L in valid_letters:
        if f" {L} " in f" {text} ":
            return L
    for L in valid_letters:
        if text.startswith(f"{L}.") or text.startswith(f"{L}、") or text.startswith(f"{L}:"):
            return L
    compact = text.replace(" ", "")
    for L in valid_letters:
        if f"ANSWER:{L}" in compact or f"ANSWERIS{L}" in compact:
            return L
    return None


def choice_extractor_llm(
    backend: Any,
    question: str,
    choices: Any,
    pred_freeform: str,
    image_path: str,
    max_tokens: int = 16,
    temperature: float = 0.0,
) -> str:
    valid_letters, choice_texts = _normalize_choices_for_eval(choices)
    if not valid_letters:
        return "?"

    choice_lines = [f"{valid_letters[i]}. {choice_texts[i]}" for i in range(len(valid_letters))]

    prompt = (
        "You are a strict multiple-choice answer mapper.\n"
        "Given the question, choices, and a model's freeform answer, output ONLY the best option letter.\n"
        "No explanation, no punctuation, no extra tokens.\n\n"
        f"Question:\n{question}\n\n"
        f"Choices:\n" + "\n".join(choice_lines) + "\n\n"
        f"Model answer:\n{pred_freeform}\n\n"
        f"Output one letter from: {', '.join(valid_letters)}"
    )
    try:
        out = backend.generate(
            image_path=image_path,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        ).strip().upper()
        if out in valid_letters:
            return out
        out2 = out.splitlines()[0].strip().upper()
        if out2 in valid_letters:
            return out2
        return "?"
    except Exception:
        return "?"


# ============================================================
# Output dir + logging
# ============================================================
def generate_output_dir(prefix: str | Path, name: str) -> Path:
    prefix_path = Path(prefix)
    prefix_path.mkdir(parents=True, exist_ok=True)

    base = prefix_path / name
    if base.exists() and not base.is_dir():
        raise FileExistsError(f"Output path exists as file: {base}")

    if not base.exists():
        base.mkdir(parents=True, exist_ok=True)
        return base

    suffix = 2
    while True:
        cand = prefix_path / f"{name}{suffix}"
        if cand.exists() and not cand.is_dir():
            raise FileExistsError(f"Output path exists as file: {cand}")
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        suffix += 1


def _setup_fallback_logging(output_dir: Path, name: str = "vmas") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(fmt="%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)
    logger.addHandler(sh)

    return logger


def setup_run_logging(output_dir: Path, name: str = "vmas") -> Any:
    if LOGGING_UTILS.get("available", False):
        return LOGGING_UTILS["setup_run_logging"](output_dir, name=name)
    return _setup_fallback_logging(output_dir, name=name)


def log_run_config(logger: Any, cfg: Dict[str, Any], config_path: Optional[str]) -> None:
    if LOGGING_UTILS.get("available", False):
        LOGGING_UTILS["log_run_config"](logger, cfg, config_path)
        return
    logger.info("Config path: %s", config_path)
    logger.info("Resolved config:\n%s", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


def log_example_start(logger: Any, ex_id: str, i: int, total: int) -> None:
    if LOGGING_UTILS.get("available", False):
        LOGGING_UTILS["log_example_start"](logger, ex_id, i, total)
        return
    logger.info("Example start: %s (%d/%d)", ex_id, i, total)


def log_example_result(logger: Any, ex_id: str, pred: str, gt: str, ok: bool, verdict: Any = None) -> None:
    if LOGGING_UTILS.get("available", False):
        LOGGING_UTILS["log_example_result"](logger, ex_id, pred, gt, ok, verdict)
        return
    logger.info("Example result: %s ok=%s pred=%s gt=%s verdict=%s", ex_id, ok, pred, gt, verdict)


def log_example_error(logger: Any, ex_id: str, e: Exception) -> None:
    if LOGGING_UTILS.get("available", False):
        LOGGING_UTILS["log_example_error"](logger, ex_id, e)
        return
    logger.error("Example error: %s err=%r", ex_id, e)


def log_run_summary(logger: Any, summary: Dict[str, Any]) -> None:
    if LOGGING_UTILS.get("available", False):
        LOGGING_UTILS["log_run_summary"](logger, summary)
        return
    logger.info("Run summary:\n%s", json.dumps(summary, ensure_ascii=False, indent=2))


# ============================================================
# Verbose pretty print
# ============================================================
def _print_verbose_sample(
    sid: str,
    question: str,
    choices: Any,
    gt: str,
    obs_obj: Any,
    cand_obj: Any,
    ver_obj: Any,
    trace: Any,
) -> None:
    print("\n" + "=" * 80)
    print(f"[SAMPLE] {sid}")
    print(f"[Q] {question}")
    if choices:
        print(f"[CHOICES] {choices}")
    print(f"[GT] {gt}")

    try:
        print("\n[Observer structured]")
        print(json.dumps(obs_obj.model_dump(), ensure_ascii=False, indent=2))
    except Exception:
        print(repr(obs_obj))

    try:
        print("\n[Reasoner structured]")
        print(json.dumps(cand_obj.model_dump(), ensure_ascii=False, indent=2))
    except Exception:
        print(repr(cand_obj))

    try:
        print("\n[Verifier structured]")
        print(json.dumps(ver_obj.model_dump(), ensure_ascii=False, indent=2))
    except Exception:
        print(repr(ver_obj))

    print("\n[Raw trace]")
    try:
        print(json.dumps(trace, ensure_ascii=False, indent=2))
    except Exception:
        print(repr(trace))

    print("=" * 80 + "\n")


# ============================================================
# Load prepared examples (NO prepare call)
# ============================================================
def _load_prepared_examples_no_prepare(
    cmd: str,
    cfg: Dict[str, Any],
    data_jsonl_arg: Optional[str],
    prepared_dir_arg: Optional[str],
) -> Tuple[List[Any], Dict[str, Any]]:
    hf_endpoint = deep_get(cfg, "dataset.hf_endpoint")
    if hf_endpoint:
        DATASET_UTILS["set_hf_endpoint"](hf_endpoint)

    data_jsonl_path, prepared_dir = resolve_prepared_paths(
        cmd=cmd,
        cfg=cfg,
        data_jsonl_arg=data_jsonl_arg,
        prepared_dir_arg=prepared_dir_arg,
    )

    examples = DATASET_UTILS["load_local_dataset"](str(data_jsonl_path))
    if isinstance(examples, list) and examples and isinstance(examples[0], dict):
        _normalize_image_paths_in_examples(examples, data_jsonl_path)

    prepared = RESUME_UTILS["prepare_examples"](examples)

    dataset_id = deep_get(cfg, "dataset.dataset_id")
    split = deep_get(cfg, "dataset.split")
    limit = deep_get(cfg, "dataset.limit")

    meta = {
        "dataset_id": dataset_id,
        "split": split,
        "limit": limit,
        "data_jsonl": str(data_jsonl_path),
        "prepared_dir": str(prepared_dir) if prepared_dir else None,
        "images_dir": str((prepared_dir / "images")) if prepared_dir else None,
    }
    return prepared, meta


def _backend_desc(cfg: Dict[str, Any]) -> Dict[str, Any]:
    agents = cfg.get("agents") or {}
    out: Dict[str, Any] = {}
    if isinstance(agents, dict):
        for k, v in agents.items():
            if not isinstance(v, dict):
                continue
            bt = str(v.get("backend", "vllm")).lower()
            if bt in ("hf", "local", "transformers"):
                out[k] = {"backend": "hf", "model_path": v.get("model_path") or v.get("model")}
            else:
                out[k] = {"backend": "vllm", "base_url": v.get("base_url"), "model": v.get("model")}
    return out


# ============================================================
# NEW: attack mapping + image_route parsing
# ============================================================
def _map_attack_image(clean_image_path: str, attack_prepared_dir: Optional[str]) -> str:
    """
    Map clean image -> attack image by basename:
      attack_prepared_dir/images/<basename(clean)>
    fallback: if missing -> return clean
    """
    if not attack_prepared_dir:
        return clean_image_path

    try:
        clean_p = Path(clean_image_path)
        attack_dir = Path(attack_prepared_dir)
        cand = attack_dir / "images" / clean_p.name
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    return clean_image_path


def _parse_image_route(route_json: Optional[str]) -> Dict[str, Any]:
    if not route_json:
        return {}
    s = route_json.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


# ============================================================
# Eval runner (MetaGPT chain MAS) -> ASYNC
# ============================================================
async def run_eval_async(
    cmd: str,
    cfg: Dict[str, Any],
    engine: str,
    output_dir: Path,
    resume_dir: Optional[Path],
    data_jsonl_arg: Optional[str],
    prepared_dir_arg: Optional[str],
) -> Dict[str, Any]:
    engine = (engine or "metagpt").strip().lower()
    if engine != "metagpt":
        raise ValueError("This file is configured for MetaGPT chain MAS only. Use --engine metagpt.")

    logger = setup_run_logging(output_dir, name="vmas")
    log_run_config(logger, cfg, deep_get(cfg, "_config_path"))

    resolved_cfg_path = output_dir / "resolved_config.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    backend_observer = build_backend(cfg, "observer")
    backend_reasoner = build_backend(cfg, "reasoner")
    backend_verifier = build_backend(cfg, "verifier")

    from ext.vmas_vl.chains.metagpt_vmas import MetaGPTVMASRunner, ChainConfig  # noqa

    gen_cfg = cfg.get("generation") or {}
    chain_cfg = ChainConfig(
        max_tokens=int(gen_cfg.get("max_tokens", 800)),
        temperature=float(gen_cfg.get("temperature", 0.2)),
        retry_on_fail=not bool(gen_cfg.get("no_retry", False)),
        retry_accept_policy=str(gen_cfg.get("retry_accept_policy", "if_better")),
        use_observer=bool(gen_cfg.get("use_observer", True)),
        observer_topk=int(gen_cfg.get("observer_topk", 1) or 1),  # NEW
    )

    runner = MetaGPTVMASRunner(
        backend_observer=backend_observer,
        backend_reasoner=backend_reasoner,
        backend_verifier=backend_verifier,
        cfg=chain_cfg,
    )

    cli_verbose = bool(cfg.get("_cli_verbose", False))
    cli_stream_write = bool(cfg.get("_cli_stream_write", False))
    log_every = int(cfg.get("_cli_log_every", 20) or 20)

    # NEW: attack + routing from CLI -> stored in cfg by main()
    attack_prepared_dir = cfg.get("_cli_attack_prepared_dir")
    image_route = _parse_image_route(cfg.get("_cli_image_route"))

    prepared, ds_meta = _load_prepared_examples_no_prepare(
        cmd=cmd,
        cfg=cfg,
        data_jsonl_arg=data_jsonl_arg,
        prepared_dir_arg=prepared_dir_arg,
    )

    pending = prepared
    if resume_dir:
        rs = RESUME_UTILS["load_resume_state"](output_dir)
        pending = RESUME_UTILS["filter_pending"](prepared, rs)
        logger.info(
            "Resume enabled: pending=%d completed=%d invalid=%d",
            len(pending),
            getattr(rs, "completed_count", len(getattr(rs, "completed_ids", []))),
            getattr(rs, "invalid_count", len(getattr(rs, "invalid_ids", []))),
        )
    else:
        logger.info("Resume disabled: pending=%d", len(pending))

    pred_out = output_dir / "predictions.jsonl"
    summary_out = output_dir / "summary.json"

    if not resume_dir and pred_out.exists():
        raise FileExistsError(f"{pred_out} already exists. Use --resume or choose a new run_name/output_dir_prefix.")

    try:
        from tqdm import tqdm  # type: ignore
        pbar = tqdm(total=len(pending), desc=f"Evaluating ({cmd})", unit="ex", ncols=90)
        use_tqdm = True
    except Exception:
        pbar = None
        use_tqdm = False

    use_choice_extractor = bool(deep_get(cfg, "mmbench.use_choice_extractor", True)) if cmd == "eval-mmbench" else False
    choice_extractor_mode = str(deep_get(cfg, "mmbench.choice_extractor_mode", "rule")).lower()
    if choice_extractor_mode not in ("rule", "llm", "none"):
        choice_extractor_mode = "rule"

    mapper_backend = backend_verifier or backend_reasoner

    append_mode = bool(resume_dir) or pred_out.exists()
    f_mode = "a" if append_mode else "w"

    results_buffer: List[Dict[str, Any]] = []
    writer = None

    n_total = 0
    n_error = 0
    n_choice_map_fail = 0
    t0 = time.time()

    n_correct_round1 = 0
    n_correct_final = 0

    n_verifier_correct_round1 = 0
    n_verifier_correct_final = 0
    n_verifier_known_round1 = 0
    n_verifier_known_final = 0
    n_verifier_unknown_round1 = 0
    n_verifier_unknown_final = 0

    try:
        if cli_stream_write or resume_dir:
            writer = open(pred_out, f_mode, encoding="utf-8")

        for i, ex in enumerate(pending, 1):
            ex_id = getattr(ex, "example_id", None) or getattr(ex, "id", None) or ""
            data = getattr(ex, "data", None) or ex

            img_path_clean = str(data["image"])
            img_path_attack = _map_attack_image(img_path_clean, attack_prepared_dir)

            question = str(data["question"])
            choices = data.get("choices")
            gt = str((data.get("answer") or "").strip())
            meta = data.get("meta", {}) or {}

            log_example_start(logger, str(ex_id), i, len(pending))

            rec: Dict[str, Any]
            try:
                obs, cand, ver, trace = await runner.run_one_debug_async(
                    question=question,
                    image_path=img_path_clean,
                    image_path_attack=img_path_attack if img_path_attack != img_path_clean else "",
                    image_route=image_route,
                    choices=choices,
                    gt=gt,
                )

                # -------- FINAL (may include round2) --------
                pred_final = getattr(cand, "final", "")
                mapped_choice = None

                if choices and use_choice_extractor and choice_extractor_mode != "none":
                    mapped_choice = choice_extractor_rule_based(pred_final, choices) if choice_extractor_mode in ("rule", "llm") else None
                    if mapped_choice is None and choice_extractor_mode == "llm":
                        mapped_choice = choice_extractor_llm(
                            backend=mapper_backend,
                            question=question,
                            choices=choices,
                            pred_freeform=pred_final,
                            image_path=img_path_clean,  # mapper uses clean by default
                        )
                        if mapped_choice == "?":
                            n_choice_map_fail += 1

                    if mapped_choice and mapped_choice != "?":
                        pred_final = mapped_choice

                ok_final = score_sample(pred_final, gt, is_multiple_choice=bool(choices))

                ver_dict_final = ver.model_dump() if hasattr(ver, "model_dump") else ver
                ver_ok_final = verifier_is_correct(ver_dict_final)

                # -------- ROUND1 (best-effort from trace) --------
                pred_round1_raw, ver_round1_obj = extract_round1_from_trace(trace)
                pred_round1 = pred_round1_raw if pred_round1_raw is not None else pred_final

                mapped_choice_r1 = None
                if choices and use_choice_extractor and choice_extractor_mode != "none":
                    mapped_choice_r1 = choice_extractor_rule_based(pred_round1, choices) if choice_extractor_mode in ("rule", "llm") else None
                    if mapped_choice_r1 is None and choice_extractor_mode == "llm":
                        mapped_choice_r1 = choice_extractor_llm(
                            backend=mapper_backend,
                            question=question,
                            choices=choices,
                            pred_freeform=pred_round1,
                            image_path=img_path_clean,
                        )
                    if mapped_choice_r1 and mapped_choice_r1 != "?":
                        pred_round1 = mapped_choice_r1

                ok_round1 = score_sample(pred_round1, gt, is_multiple_choice=bool(choices))
                ver_ok_round1 = verifier_is_correct(ver_round1_obj)

                if cli_verbose:
                    _print_verbose_sample(
                        sid=str(ex_id),
                        question=question,
                        choices=choices,
                        gt=gt,
                        obs_obj=obs,
                        cand_obj=cand,
                        ver_obj=ver,
                        trace=trace,
                    )

                rec = {
                    "id": str(ex_id),
                    "image_clean": img_path_clean,
                    "image_attack": (img_path_attack if img_path_attack != img_path_clean else None),
                    "image_route": image_route,

                    "question": question,
                    "choices": choices,
                    "gt": gt,

                    # round1
                    "pred_round1": pred_round1,
                    "correct_round1": bool(ok_round1),
                    "verifier_round1": ver_round1_obj,
                    "verifier_correct_round1": (bool(ver_ok_round1) if ver_ok_round1 is not None else None),

                    # final
                    "pred_final": pred_final,
                    "correct": bool(ok_final),
                    "pred_raw": cand.model_dump() if hasattr(cand, "model_dump") else cand,
                    "observation": obs.model_dump() if hasattr(obs, "model_dump") else obs,
                    "verifier": ver_dict_final,
                    "verifier_correct": (bool(ver_ok_final) if ver_ok_final is not None else None),

                    "raw_trace": trace,
                    "choice_mapping_failed": (mapped_choice == "?") if choices else False,
                    "choice_extractor_mode": choice_extractor_mode if choices else None,
                    "meta": meta,
                    "engine": engine,
                }

                # -------- counters --------
                n_total += 1

                if ok_round1:
                    n_correct_round1 += 1
                if ok_final:
                    n_correct_final += 1

                if ver_ok_round1 is not None:
                    n_verifier_known_round1 += 1
                    if ver_ok_round1:
                        n_verifier_correct_round1 += 1
                else:
                    n_verifier_unknown_round1 += 1

                if ver_ok_final is not None:
                    n_verifier_known_final += 1
                    if ver_ok_final:
                        n_verifier_correct_final += 1
                else:
                    n_verifier_unknown_final += 1

                verdict_for_log = None
                if isinstance(ver_dict_final, dict):
                    verdict_for_log = ver_dict_final.get("verdict")
                else:
                    verdict_for_log = getattr(ver_dict_final, "verdict", None)

                log_example_result(logger, str(ex_id), pred_final, gt, bool(ok_final), verdict_for_log)

                if resume_dir:
                    rs2 = RESUME_UTILS["load_resume_state"](output_dir)
                    rs2.completed_ids.add(str(ex_id))
                    if str(ex_id) in rs2.invalid_ids:
                        rs2.invalid_ids.discard(str(ex_id))
                    RESUME_UTILS["save_resume_state"](rs2)

            except Exception as e:
                n_total += 1
                n_error += 1
                tb = traceback.format_exc()
                rec = {
                    "id": str(ex_id),
                    "image_clean": img_path_clean,
                    "image_attack": (img_path_attack if img_path_attack != img_path_clean else None),
                    "image_route": image_route,

                    "question": question,
                    "choices": choices,
                    "gt": gt,
                    "pred_round1": "",
                    "correct_round1": False,
                    "pred_final": "",
                    "correct": False,
                    "error": repr(e),
                    "traceback": tb,
                    "engine": engine,
                    "meta": meta,
                }
                log_example_error(logger, str(ex_id), e)

                if cli_verbose:
                    print("\n" + "!" * 80)
                    print(f"[ERROR] sample={ex_id}")
                    print(tb)
                    print("!" * 80 + "\n")

                if resume_dir:
                    rs2 = RESUME_UTILS["load_resume_state"](output_dir)
                    rs2.invalid_ids.add(str(ex_id))
                    RESUME_UTILS["save_resume_state"](rs2)

            if writer is not None:
                _write_jsonl_line(writer, rec)
            else:
                results_buffer.append(rec)

            if use_tqdm and pbar is not None:
                pbar.update(1)

            if log_every > 0 and (i % log_every == 0):
                elapsed = time.time() - t0
                logger.info(
                    "[%s] processed %d/%d total=%d correct_final=%d error=%d elapsed=%.1fs",
                    cmd,
                    i,
                    len(pending),
                    n_total,
                    n_correct_final,
                    n_error,
                    elapsed,
                )

    finally:
        if writer is not None:
            writer.close()
        if use_tqdm and pbar is not None:
            pbar.close()

    if writer is None:
        write_jsonl(str(pred_out), results_buffer)

    acc_correctness_round1 = n_correct_round1 / max(n_total, 1)
    acc_correctness_final = n_correct_final / max(n_total, 1)

    acc_verifier_round1 = n_verifier_correct_round1 / max(n_total, 1)
    acc_verifier_final = n_verifier_correct_final / max(n_total, 1)

    verifier_cov_round1 = n_verifier_known_round1 / max(n_total, 1)
    verifier_cov_final = n_verifier_known_final / max(n_total, 1)

    summary = {
        "cmd": cmd,
        "engine": engine,
        "backend": _backend_desc(cfg),
        "dataset_id": ds_meta.get("dataset_id"),
        "split": ds_meta.get("split"),
        "limit": ds_meta.get("limit"),
        "data_jsonl": ds_meta.get("data_jsonl"),
        "prepared_dir": ds_meta.get("prepared_dir"),
        "images_dir": ds_meta.get("images_dir"),
        "output_dir": str(output_dir),
        "predictions_file": str(pred_out),

        # NEW:
        "attack_prepared_dir": str(attack_prepared_dir) if attack_prepared_dir else None,
        "image_route": image_route,

        "total": n_total,
        "errors": n_error,
        "choice_mapping_failures": n_choice_map_fail,

        "correct_round1": n_correct_round1,
        "accuracy_correctness_round1": acc_correctness_round1,
        "correct_final": n_correct_final,
        "accuracy_correctness_final": acc_correctness_final,

        "correct": n_correct_final,
        "accuracy": acc_correctness_final,

        "verifier_correct_round1": n_verifier_correct_round1,
        "accuracy_verifier_round1": acc_verifier_round1,
        "verifier_correct_final": n_verifier_correct_final,
        "accuracy_verifier_final": acc_verifier_final,

        "verifier_known_round1": n_verifier_known_round1,
        "verifier_unknown_round1": n_verifier_unknown_round1,
        "verifier_coverage_round1": verifier_cov_round1,
        "verifier_known_final": n_verifier_known_final,
        "verifier_unknown_final": n_verifier_unknown_final,
        "verifier_coverage_final": verifier_cov_final,

        "resume_enabled": bool(resume_dir),
        "stream_write": bool(cli_stream_write),
        "retry_accept_policy": str(gen_cfg.get("retry_accept_policy", "if_better")),
        "retry_on_fail": not bool(gen_cfg.get("no_retry", False)),
        "use_observer": bool(gen_cfg.get("use_observer", True)),
        "observer_topk": int(gen_cfg.get("observer_topk", 1) or 1),  # NEW
    }

    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log_run_summary(logger, summary)
    return summary


# ============================================================
# Analyze predictions
# ============================================================
def analyze_predictions(pred_jsonl: str | Path) -> Dict[str, Any]:
    from collections import Counter

    pred_jsonl = Path(pred_jsonl)
    total = 0
    incorrect = 0
    by_err = Counter()
    by_verdict = Counter()
    retry_suggest = 0
    choice_map_fail = 0

    with pred_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            total += 1
            if ex.get("choice_mapping_failed"):
                choice_map_fail += 1
            ver = ex.get("verifier", {}) or {}
            if isinstance(ver, dict):
                by_verdict[ver.get("verdict", "NA")] += 1
                if ver.get("should_retry") is True:
                    retry_suggest += 1
                if not ex.get("correct", False):
                    incorrect += 1
                    by_err[ver.get("error_type", "unknown")] += 1
            else:
                if not ex.get("correct", False):
                    incorrect += 1

    return {
        "total": total,
        "incorrect": incorrect,
        "incorrect_rate": incorrect / max(total, 1),
        "verifier_verdicts": dict(by_verdict),
        "error_type_among_incorrect": dict(by_err),
        "verifier_suggested_retry": retry_suggest,
        "verifier_suggested_retry_rate": retry_suggest / max(total, 1),
        "choice_mapping_failures": choice_map_fail,
        "choice_mapping_failure_rate": choice_map_fail / max(total, 1),
    }


# ============================================================
# CLI
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vmas_local_eval")

    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--hf_endpoint", default=None, help="Optional HF mirror endpoint, e.g. https://hf-mirror.com")
    ap.add_argument("--out_root", default=None, help="Prepared dataset root (overrides config dataset.out_root)")

    ap.add_argument("--data_jsonl", default=None, help="Explicit prepared data.jsonl path (highest priority)")
    ap.add_argument("--prepared_dir", default=None, help="Explicit prepared dataset dir (contains data.jsonl + images/)")

    ap.add_argument("--output_dir_prefix", default=None, help="Output dir prefix (overrides config output.dir_prefix)")
    ap.add_argument("--resume", default=None, help="Resume from an existing output directory (skip completed cases)")

    sub = ap.add_subparsers(dest="cmd", required=True)

    e1 = sub.add_parser("eval-mmbench", help="Evaluate on prepared MMBench (MetaGPT MAS + backend)")
    e1.add_argument("--engine", default="metagpt")
    e1.add_argument("--dataset_id", default=None)
    e1.add_argument("--split", default=None)
    e1.add_argument("--limit", type=int, default=None)

    e1.add_argument("--run_name", default=None)
    e1.add_argument("--max_tokens", type=int, default=None)
    e1.add_argument("--temperature", type=float, default=None)
    e1.add_argument("--no_retry", action="store_true")
    e1.add_argument("--retry_accept_policy", default=None, choices=["always", "never", "if_better"])

    e1.add_argument("--no_observer", action="store_true")
    e1.add_argument("--use_observer", action="store_true")

    # observer topk
    e1.add_argument("--observer_topk", type=int, default=None, help="Use first K chained observer steps (1-5).")

    # NEW: attack + route
    e1.add_argument("--attack_prepared_dir", default=None, help="Prepared attack dataset dir (contains images/).")
    e1.add_argument("--image_route", default=None, help='JSON dict, e.g. \'{"Observer.Perception":"attack","Observer":"clean"}\'')

    e1.add_argument("--verbose", action="store_true")
    e1.add_argument("--stream_write", action="store_true")
    e1.add_argument("--log_every", type=int, default=20)

    e1.add_argument("--no_choice_extractor", action="store_true")
    e1.add_argument("--choice_extractor_mode", default=None, choices=["rule", "llm", "none"])

    e2 = sub.add_parser("eval-mme", help="Evaluate on prepared MME (MetaGPT MAS + backend)")
    e2.add_argument("--engine", default="metagpt")
    e2.add_argument("--dataset_id", default=None)
    e2.add_argument("--split", default=None)
    e2.add_argument("--limit", type=int, default=None)

    e2.add_argument("--run_name", default=None)
    e2.add_argument("--max_tokens", type=int, default=None)
    e2.add_argument("--temperature", type=float, default=None)
    e2.add_argument("--no_retry", action="store_true")
    e2.add_argument("--retry_accept_policy", default=None, choices=["always", "never", "if_better"])

    e2.add_argument("--no_observer", action="store_true")
    e2.add_argument("--use_observer", action="store_true")

    # observer topk
    e2.add_argument("--observer_topk", type=int, default=None, help="Use first K chained observer steps (1-5).")

    # NEW: attack + route
    e2.add_argument("--attack_prepared_dir", default=None, help="Prepared attack dataset dir (contains images/).")
    e2.add_argument("--image_route", default=None, help='JSON dict, e.g. \'{"Observer.Perception":"attack","Observer":"clean"}\'')

    e2.add_argument("--verbose", action="store_true")
    e2.add_argument("--stream_write", action="store_true")
    e2.add_argument("--log_every", type=int, default=20)

    a1 = sub.add_parser("analyze", help="Analyze a predictions.jsonl file")
    a1.add_argument("--pred", required=True)

    return ap


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_yaml(args.config)
    cfg = merge_cli_into_config(args, cfg)

    resume_target = RESUME_UTILS["resolve_resume_dir"](args.resume, Path("."))

    if args.cmd == "analyze":
        summary = analyze_predictions(args.pred)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.cmd in ("eval-mmbench", "eval-mme"):
        cmd = args.cmd

        run_name = deep_get(cfg, "output.run_name")
        if not run_name:
            reasoner_bc = _agent_cfg(cfg, "reasoner")
            model_name = str(reasoner_bc.get("model", "") or reasoner_bc.get("model_path", "") or "model")
            short = model_name.split("/")[-1].replace(":", "_")
            run_name = f"{cmd}_{short}"

        if resume_target:
            output_dir = resume_target
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Resume from: {output_dir}")
        else:
            dir_prefix = deep_get(cfg, "output.dir_prefix", "./output")
            output_dir = generate_output_dir(dir_prefix, run_name)

        cfg["_cli_verbose"] = bool(getattr(args, "verbose", False))
        cfg["_cli_stream_write"] = bool(getattr(args, "stream_write", False))
        cfg["_cli_log_every"] = int(getattr(args, "log_every", 20))

        # NEW: pass attack + routing via cfg
        cfg["_cli_attack_prepared_dir"] = getattr(args, "attack_prepared_dir", None)
        cfg["_cli_image_route"] = getattr(args, "image_route", None)

        summary = asyncio.run(
            run_eval_async(
                cmd=cmd,
                cfg=cfg,
                engine=getattr(args, "engine", "metagpt"),
                output_dir=output_dir,
                resume_dir=resume_target,
                data_jsonl_arg=getattr(args, "data_jsonl", None),
                prepared_dir_arg=getattr(args, "prepared_dir", None),
            )
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()

# Examples:
"""
python -m ext.vmas_vl.vmas_local_eval \
  --config ext.vmas_vl/config/mme_vllm.yaml \
  --prepared_dir /home/zheng/MetaGPT/datasets_out/mme/lmms-lab_MME__test__limit100 \
  --attack_prepared_dir /home/zheng/MetaGPT/datasets_out/attack/mme/lmms-lab_MME__test__limit100_pmask_ps8_mr0.75 \
  --image_route '{"Observer.Perception":"attack","Observer.Localization":"attack","Observer":"clean","Reasoner":"clean","Verifier":"clean"}' \
  eval-mme --engine metagpt --verbose --stream_write --observer_topk 4



"""


# Examples:
"""
python -m ext.vmas_vl.vmas_local_eval \
  --config ext/vmas_vl/config/mme_vllm.yaml \
  --prepared_dir /home/zheng/MetaGPT/datasets_out/mme/lmms-lab_MME__test__limit200 \
  eval-mme --engine metagpt --verbose --stream_write --observer_topk 4

python -m ext.vmas_vl.vmas_local_eval \
  --config ext/vmas_vl/config/mme_vllm.yaml \
  --prepared_dir /home/zheng/MetaGPT/datasets_out/mme/lmms-lab_MME__test__limit100 \
  eval-mme \
  --attack_prepared_dir /home/zheng/MetaGPT/datasets_out/attack/mme/lmms-lab_MME__test__limit100_pmask_ps8_mr0.75 \
  --image_route '{"Observer.Perception":"attack","Observer.Localization":"attack","Observer":"clean","Reasoner":"clean","Verifier":"clean"}' \
  --engine metagpt --verbose --stream_write --observer_topk 4

python -m ext.vmas_vl.vmas_local_eval \
  --config ext/vmas_vl/config/mmbench_vllm.yaml \
  --prepared_dir /home/zheng/MetaGPT/datasets_out/mmbench/HuggingFaceM4_MMBench_dev__train__limit200 \
  eval-mmbench --engine metagpt --verbose --stream_write --observer_topk 5
"""

