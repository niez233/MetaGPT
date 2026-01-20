# -*- coding: utf-8 -*-
"""
Filename: metagpt_vmas.py
Adjusted: 2026-01-13

Purpose:
- Stable MetaGPT chain MAS: Observer -> Reasoner -> Verifier (+ optional 1 retry)
- IMPORTANT FIXES:
  1) NO TeamLeader() (it may initialize MetaGPT default LLM/provider -> httpx AsyncClient -> loop-close aclose crash)
  2) Precise role triggers (no _watch([Message])) to avoid repeated execution explosion
  3) Runner is async-only; DO NOT call asyncio.run() inside runner
  4) Force Role(llm=None) to prevent MetaGPT default LLM/provider creation
- All calls via injected backends:
  - vLLM OpenAI-compatible backend (HTTP)
  - Local HF backend (transformers)

PATCH (2026-01-12):
- Fix answer mapping errors caused by MMBench choices being dict {"A": "...", "B":"..."}:
  normalize and render choices as "A. text" consistently in Reasoner/Verifier.
  Provide explicit valid option letters; add strict verifier-side format checks.

PATCH (2026-01-13):
- Make backend.generate() calls async-safe using asyncio.to_thread to avoid blocking loop
  (critical for local transformers inference).

NEW (2026-01-13b):
- Chain-style multi-observer with top-k roles:
  Perception -> Localization -> Counting -> OCR -> Commonsense (take first K)
  Each step input = image + previous step JSON output
  Aggregate into Observation + save sub_observations; last step output as Observation.handoff
  Reasoner prioritizes Observation.handoff as primary input.

NEW (2026-01-13c):
- Debug prev_text propagation:
  Add "prev_text" field into each sub-observation output JSON, so you can verify
  the exact previous-step JSON string that was injected into the prompt.

NEW (2026-01-13d) [THIS PATCH]:
- Dual image inputs (clean + attack) and per-agent/subrole routing:
  Payload supports:
    - image_path_clean
    - image_path_attack
    - image_route: dict controlling which agent/subrole uses attack
      keys examples:
        "Observer": "clean|attack" (default for all observer subroles)
        "Observer.Perception": "attack"
        "Reasoner": "attack"
        "Verifier": "clean"
  If attack path missing/empty, fallback to clean automatically.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

# ============================================================
# Chain-style multi-observer prompts (ORDER MATTERS)
# ============================================================
ROLE_PROMPTS: Dict[str, str] = {
    "Perception": "You are a precise visual describer. Focus on salient objects and attributes.",
    "Localization": "You reason about spatial relations (left/right/top, distances, relative positions).",
    "Counting": "You are a careful counter. Count distinct instances and justify briefly.",
    "OCR": "You read visible text in the image. Return text spans verbatim if possible.",
    "Commonsense": "You connect visual cues with commonsense/world knowledge to answer why/how.",
}
ROLE_ORDER: List[str] = list(ROLE_PROMPTS.keys())

# ============================================================
# VisualChainSystem-like structs
# ============================================================
@dataclass
class Observation:
    objects: List[Any] = field(default_factory=list)
    ocr_text_blocks: List[Any] = field(default_factory=list)
    scene_summary: str = ""
    uncertainties: List[str] = field(default_factory=list)
    focus_suggestions: List[str] = field(default_factory=list)

    # NEW: chain outputs
    sub_observations: List[Dict[str, Any]] = field(default_factory=list)  # per-step JSON outputs
    handoff: Dict[str, Any] = field(default_factory=dict)  # final step output (primary handoff to reasoner)

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Candidate:
    final: str = ""
    rationale_brief: str = ""
    cited: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Verifier:
    verdict: str = "NA"  # PASS / FAIL
    error_type: str = "unknown"
    issues: List[str] = field(default_factory=list)
    fix_hint: str = ""
    should_retry: bool = False

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChainConfig:
    max_tokens: int = 800
    temperature: float = 0.2
    retry_on_fail: bool = True
    retry_accept_policy: str = "if_better"  # always/never/if_better
    use_observer: bool = True

    # NEW: number of chained observer steps (take first K from ROLE_ORDER)
    observer_topk: int = 1


# ============================================================
# MetaGPT imports (orchestration)
# ============================================================
from metagpt.actions import Action, UserRequirement
from metagpt.logs import logger
from metagpt.roles import Role
from metagpt.schema import Message
from metagpt.team import Team


# ============================================================
# Utils
# ============================================================
def _safe_json_extract(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = text.strip()

    m = re.search(r"```json\s*(\{.*?\})\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass

    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass

    m2 = re.search(r"(\{.*\})", s, re.DOTALL)
    if m2:
        try:
            obj = json.loads(m2.group(1).strip())
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    return None


def _clamp01(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return 0.5
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _norm_yesno(s: str) -> Optional[str]:
    t = (s or "").strip().lower()
    if t in ("yes", "y", "true", "1"):
        return "yes"
    if t in ("no", "n", "false", "0"):
        return "no"
    return None


def score_sample(pred: str, gt: str, is_multiple_choice: bool) -> bool:
    pred_t = (pred or "").strip()
    gt_t = (gt or "").strip()

    if is_multiple_choice:
        return pred_t.upper() == gt_t.upper()

    gt_yn = _norm_yesno(gt_t)
    if gt_yn is not None:
        pred_yn = _norm_yesno(pred_t)
        return pred_yn == gt_yn

    return pred_t.lower() == gt_t.lower()


def _select_by_policy(
    policy: str,
    cand1: Candidate,
    ok1: bool,
    cand2: Candidate,
    ok2: bool,
) -> Candidate:
    policy = (policy or "if_better").strip().lower()
    if policy == "never":
        return cand1
    if policy == "always":
        return cand2

    # if_better
    if ok2 and not ok1:
        return cand2
    if ok1 and not ok2:
        return cand1
    if ok1 and ok2:
        return cand2  # both correct -> prefer retry result (usually cleaner)

    # both incorrect -> higher confidence wins
    if cand2.confidence > cand1.confidence + 1e-6:
        return cand2
    return cand1


def _cause_name(m: Message) -> str:
    """
    MetaGPT版本差异：Message.cause_by 可能是 Action类，也可能是 Action实例。
    - 类：SolveWithReasoner.__name__ == "SolveWithReasoner"
    - 实例：type(cb).__name__ == "SolveWithReasoner"
    """
    cb = getattr(m, "cause_by", None)
    if cb is None:
        return ""

    # class
    if isinstance(cb, type):
        return getattr(cb, "__name__", str(cb))

    # instance
    return getattr(getattr(cb, "__class__", None), "__name__", str(cb))


def _looks_like_obs(obj: Dict[str, Any]) -> bool:
    # keep backward compatibility
    return "scene_summary" in obj and ("ocr_text_blocks" in obj or "objects" in obj)


def _looks_like_cand(obj: Dict[str, Any]) -> bool:
    return "final" in obj and ("confidence" in obj or "rationale_brief" in obj)


def _looks_like_ver(obj: Dict[str, Any]) -> bool:
    return "verdict" in obj and ("should_retry" in obj or "error_type" in obj)


def _find_latest_case_payload(memories: List[Message]) -> Dict[str, Any]:
    """
    We pass idea as JSON:
      legacy:
        {"image_path": "...", "question":"...", "choices":..., "gt":"...", "fix_hint":""}
      new:
        {
          "image_path_clean": "...",
          "image_path_attack": "...",
          "image_route": {...},
          "question":"...", "choices":..., "gt":"...", "fix_hint":""
        }

    IMPORTANT:
    - Do NOT rely on cause_by==UserRequirement.
    - MetaGPT message flow may insert other messages; so scan backward for JSON payload shape.
    """
    for m in reversed(memories or []):
        obj = _safe_json_extract(getattr(m, "content", "") or "")
        if not isinstance(obj, dict):
            continue
        if ("image_path" in obj or "image_path_clean" in obj) and "question" in obj:
            return obj
    return {}


def _find_latest_json_by_cause(memories: List[Message], cause: str) -> Optional[Dict[str, Any]]:
    """
    1) 首选：按 cause_name 精确匹配（兼容 cause_by 为类/实例）
    2) Fallback：如果匹配不到，就在最近消息里找“形状像目标对象”的 JSON
       - cause == "ObserveImage"       -> Observation shape
       - cause == "SolveWithReasoner"  -> Candidate shape
       - cause == "JudgeWithVerifier"  -> Verifier shape
    """
    # 1) strict by cause
    for m in reversed(memories or []):
        if _cause_name(m) != cause:
            continue
        obj = _safe_json_extract(getattr(m, "content", "") or "")
        if isinstance(obj, dict):
            return obj

    # 2) fallback by shape
    want = cause
    for m in reversed(memories or []):
        obj = _safe_json_extract(getattr(m, "content", "") or "")
        if not isinstance(obj, dict):
            continue

        if want == "ObserveImage" and _looks_like_obs(obj):
            return obj
        if want == "SolveWithReasoner" and _looks_like_cand(obj):
            return obj
        if want == "JudgeWithVerifier" and _looks_like_ver(obj):
            return obj

    return None


def _uniq_str(xs: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in xs:
        t = (x or "").strip()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


# ============================================================
# NEW: dual-image routing utils
# ============================================================
def _payload_image_clean(payload: Dict[str, Any]) -> str:
    # backward compatible with legacy "image_path"
    return str(payload.get("image_path_clean") or payload.get("image_path") or "").strip()


def _payload_image_attack(payload: Dict[str, Any]) -> str:
    return str(payload.get("image_path_attack") or "").strip()


def _payload_route(payload: Dict[str, Any]) -> Dict[str, Any]:
    r = payload.get("image_route") or {}
    return r if isinstance(r, dict) else {}


def _pick_image_path(payload: Dict[str, Any], agent: str, subrole: str = "") -> str:
    """
    Decide whether this agent/subrole uses clean or attack image.

    Keys supported in image_route:
      - "Observer": "attack" -> all Observer subroles default to attack
      - "Observer.Perception": "attack" -> only this subrole uses attack
      - "Reasoner": "attack"
      - "Verifier": "clean"
    """
    clean = _payload_image_clean(payload)
    attack = _payload_image_attack(payload)
    route = _payload_route(payload)

    key = f"{agent}.{subrole}" if subrole else agent
    mode = str(route.get(key, route.get(agent, "clean"))).strip().lower()

    if mode == "attack" and attack:
        return attack
    return clean


# ----------------------------
# Choice normalization helpers
# ----------------------------
ChoicesType = Union[None, Dict[str, Any], List[Any], Tuple[Any, ...]]


def _normalize_choices(choices: ChoicesType) -> Tuple[List[str], List[str], str]:
    """
    Normalize choices into:
      - choice_lines: ["A. xxx", "B. yyy", ...]
      - valid_letters: ["A","B",...]
      - choices_text: "Choices:\\nA. xxx\\nB. yyy"
    Supports:
      - dict: {"A":"...", "B":"..."}  (MMBench prepared format)
      - list/tuple: ["...", "..."]   (generic format)
    """
    if not choices:
        return [], [], ""

    choice_lines: List[str] = []
    valid_letters: List[str] = []

    if isinstance(choices, dict):
        keys = [str(k).strip() for k in choices.keys()]
        keys_sorted = sorted(keys, key=lambda x: (len(x), x))
        for k in keys_sorted:
            v = choices.get(k)
            choice_lines.append(f"{k}. {v}")
            valid_letters.append(k)
    else:
        seq = list(choices)
        letters = [chr(ord("A") + i) for i in range(len(seq))]
        for i, c in enumerate(seq):
            choice_lines.append(f"{letters[i]}. {c}")
            valid_letters.append(letters[i])

    choices_text = "Choices:\n" + "\n".join(choice_lines)
    return choice_lines, valid_letters, choices_text


def _extract_single_letter(s: str) -> str:
    """
    Best-effort extract an option letter from candidate final.
    - Accepts "A", "a", "A.", "(A)", "Answer: A", etc.
    Returns uppercase letter or "".
    """
    if not s:
        return ""
    t = (s or "").strip().upper()
    if len(t) == 1 and t.isalpha():
        return t
    m = re.search(r"\b([A-Z])\b", t)
    if m:
        return m.group(1)
    m2 = re.search(r"\(([A-Z])\)", t)
    if m2:
        return m2.group(1)
    m3 = re.search(r"ANSWER\s*[:：]?\s*([A-Z])\b", t)
    if m3:
        return m3.group(1)
    return ""


# ============================================================
# Actions (NO MetaGPT default _aask; only call injected backend.generate)
# ============================================================
class StartChain(Action):
    """
    A tiny non-LLM action that "dispatches" the JSON payload.
    This replaces TeamLeader to avoid MetaGPT default provider/client initialization.
    """
    name: str = "StartChain"

    async def run(self, payload_json: str) -> str:
        obj = _safe_json_extract(payload_json)
        if not isinstance(obj, dict) or "question" not in obj:
            logger.warning("StartChain: payload does not look like expected JSON with question.")
        # allow legacy or new image keys
        if isinstance(obj, dict) and not (("image_path" in obj) or ("image_path_clean" in obj)):
            logger.warning("StartChain: payload missing image_path/image_path_clean.")
        return payload_json.strip()


class ObserveImage(Action):
    """
    CHAINED observer:
      step_i input = image + previous step output JSON
      steps = ROLE_ORDER[:cfg.observer_topk]
      aggregate into Observation + sub_observations; last step output as Observation.handoff

    DEBUG:
      Each sub-step output JSON includes:
        - prev_text: the exact string passed as "Previous sub-agent JSON:" in the prompt

    NEW:
      Choose image per subrole via payload.image_route
    """
    name: str = "ObserveImage"

    def __init__(self, backend: Any, cfg: ChainConfig):
        super().__init__()
        self.backend = backend
        self.cfg = cfg

    async def _step(self, image_path: str, role: str, prev: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
        sys = ROLE_PROMPTS.get(role, "You are a helpful assistant for visual tasks.")

        # IMPORTANT: prev_text is the EXACT string we inject into the prompt.
        prev_text = json.dumps(prev, ensure_ascii=False) if isinstance(prev, dict) and prev else ""

        prompt = f"""
{sys}

You are an Observer sub-agent in a CHAIN.

Inputs:
- You always see the image.
- You also receive the previous sub-agent output JSON (may be empty). Use it as context, but correct it if wrong.

Previous sub-agent JSON:
{prev_text}

Output ONLY JSON (no markdown, no extra text):
{{
  "role": "{role}",
  "prev_text": "string",
  "scene_summary": "string",
  "objects": [],
  "ocr_text_blocks": [],
  "uncertainties": ["..."],
  "focus_suggestions": ["..."],
  "confidence": 0.0
}}
""".strip()

        raw = await asyncio.to_thread(
            self.backend.generate,
            image_path=image_path,
            prompt=prompt,
            max_tokens=min(int(self.cfg.max_tokens), 600),
            temperature=min(float(self.cfg.temperature), 0.3),
        )

        obj = _safe_json_extract(raw) or {}
        if not isinstance(obj, dict):
            obj = {}

        # hard-set role, and also attach prev_text for debugging
        obj["role"] = role
        obj["prev_text"] = prev_text

        # normalize common fields (avoid missing keys)
        obj.setdefault("scene_summary", "")
        obj.setdefault("objects", [])
        obj.setdefault("ocr_text_blocks", [])
        obj.setdefault("uncertainties", [])
        obj.setdefault("focus_suggestions", [])
        obj.setdefault("confidence", 0.5)

        return obj, raw

    async def run(self, payload: Dict[str, Any]) -> Tuple[Observation, str]:
        topk = int(getattr(self.cfg, "observer_topk", 1) or 1)
        topk = max(1, min(topk, len(ROLE_ORDER)))
        roles = ROLE_ORDER[:topk]

        sub_obs: List[Dict[str, Any]] = []
        raw_list: List[str] = []

        agg_scene_parts: List[str] = []
        agg_objects: List[Any] = []
        agg_ocr: List[Any] = []
        agg_unc: List[str] = []
        agg_focus: List[str] = []

        prev: Optional[Dict[str, Any]] = None
        for r in roles:
            # NEW: select image per Observer subrole
            image_path = _pick_image_path(payload, "Observer", r)

            obj, raw = await self._step(image_path=image_path, role=r, prev=prev)
            raw_list.append(raw)
            sub_obs.append(obj)

            # chain ONLY a clean payload to avoid prev_text recursive explosion
            prev = {
                "role": obj.get("role", ""),
                "scene_summary": obj.get("scene_summary", ""),
                "objects": obj.get("objects", []),
                "ocr_text_blocks": obj.get("ocr_text_blocks", []),
                "uncertainties": obj.get("uncertainties", []),
                "focus_suggestions": obj.get("focus_suggestions", []),
                "confidence": obj.get("confidence", 0.5),
            }

            scene = str(obj.get("scene_summary", "")).strip()
            if scene:
                agg_scene_parts.append(f"[{r}] {scene}")

            agg_objects.extend(list(obj.get("objects", []) or []))
            agg_ocr.extend(list(obj.get("ocr_text_blocks", []) or []))
            agg_unc.extend([str(x) for x in (obj.get("uncertainties", []) or [])])
            agg_focus.extend([str(x) for x in (obj.get("focus_suggestions", []) or [])])

        obs = Observation(
            scene_summary="\n".join(agg_scene_parts).strip() or "(observer empty)",
            objects=agg_objects,
            ocr_text_blocks=agg_ocr,
            uncertainties=_uniq_str(agg_unc),
            focus_suggestions=_uniq_str(agg_focus),
            sub_observations=sub_obs,
            handoff=dict(prev or {}),
        )
        return obs, "\n\n---\n\n".join(raw_list)


class SolveWithReasoner(Action):
    name: str = "SolveWithReasoner"

    def __init__(self, backend: Any, cfg: ChainConfig):
        super().__init__()
        self.backend = backend
        self.cfg = cfg

    async def run(
        self,
        image_path: str,
        question: str,
        choices: ChoicesType,
        observation: Optional[Observation],
        fix_hint: str = "",
    ) -> Tuple[Candidate, str]:
        _, valid_letters, choices_text = _normalize_choices(choices)
        valid_letters_text = ", ".join(valid_letters) if valid_letters else ""

        obs_text = ""
        handoff_text = ""
        if observation is not None:
            obs_text = json.dumps(observation.model_dump(), ensure_ascii=False)
            try:
                if isinstance(observation.handoff, dict) and observation.handoff:
                    handoff_text = json.dumps(observation.handoff, ensure_ascii=False)
            except Exception:
                handoff_text = ""

        prompt = f"""
You are the Reasoner agent for benchmark VQA.

Question:
{question.strip()}

{choices_text}

Valid option letters:
{valid_letters_text}

Primary Observer Handoff (USE THIS FIRST):
{handoff_text}

Full Aggregated Observer JSON (for reference):
{obs_text}

Verifier fix hint (if any; follow it):
{(fix_hint or "").strip()}

STRICT RULES:
- If Choices are provided, final MUST be EXACTLY ONE option letter and NOTHING ELSE.
  - Output ONLY one letter from the valid letters list.
  - Do NOT output "yes/no" for multiple-choice questions.
  - Do NOT output the option text; output only the letter.
- If NO Choices are provided AND the question says "Please answer yes or no.", final MUST be exactly "yes" or "no" (lowercase).
- If NO Choices are provided and it is not a yes/no question, answer with a short plain text final.

Output ONLY JSON:
{{
  "final": "string",
  "rationale_brief": "1-2 sentences",
  "cited": {{}},
  "confidence": 0.0
}}
""".strip()

        raw = await asyncio.to_thread(
            self.backend.generate,
            image_path=image_path,
            prompt=prompt,
            max_tokens=int(self.cfg.max_tokens),
            temperature=float(self.cfg.temperature),
        )

        obj = _safe_json_extract(raw) or {}
        cand = Candidate(
            final=str(obj.get("final", "")).strip(),
            rationale_brief=str(obj.get("rationale_brief", "")).strip(),
            cited=dict(obj.get("cited", {}) or {}),
            confidence=_clamp01(obj.get("confidence", 0.5)),
        )

        if "please answer yes or no" in question.lower():
            yn = _norm_yesno(cand.final)
            if yn is not None:
                cand.final = yn

        # If MCQ: ensure final is a single letter when possible (best-effort)
        if valid_letters:
            letter = _extract_single_letter(cand.final)
            if letter:
                cand.final = letter

        return cand, raw


class JudgeWithVerifier(Action):
    name: str = "JudgeWithVerifier"

    def __init__(self, backend: Any, cfg: ChainConfig):
        super().__init__()
        self.backend = backend
        self.cfg = cfg

    async def run(
        self,
        image_path: str,
        question: str,
        choices: ChoicesType,
        gt: str,
        candidate: Candidate,
        observation: Optional[Observation],
    ) -> Tuple[Verifier, str]:
        obs_text = json.dumps(observation.model_dump(), ensure_ascii=False) if observation else ""
        handoff_text = ""
        if observation and isinstance(observation.handoff, dict) and observation.handoff:
            try:
                handoff_text = json.dumps(observation.handoff, ensure_ascii=False)
            except Exception:
                handoff_text = ""

        _, valid_letters, choices_text = _normalize_choices(choices)
        valid_letters_text = ", ".join(valid_letters) if valid_letters else ""

        prompt = f"""
You are the Verifier/Judge agent for benchmark evaluation.

Question:
{question.strip()}

{choices_text}

Valid option letters:
{valid_letters_text}

GT:
{(gt or "").strip()}

Candidate final:
{candidate.final}

Candidate rationale_brief:
{candidate.rationale_brief}

Primary Observer Handoff:
{handoff_text}

Full Aggregated Observer JSON:
{obs_text}

Rules:
- If Choices are provided (multiple-choice):
  - Candidate final MUST be exactly ONE valid option letter only (from the valid letters list).
  - PASS iff candidate letter matches GT letter exactly (case-insensitive).
  - If candidate is not a single valid letter -> verdict FAIL with error_type="answer_mapping".
- If NO Choices are provided and GT is yes/no:
  - Normalize candidate and GT to lowercase yes/no. PASS iff they match.
  - If candidate is not yes/no -> verdict FAIL with error_type="answer_mapping".
- Otherwise (free-form, no choices, not yes/no):
  - PASS iff candidate final matches GT exactly after trimming (case-insensitive compare is allowed only if GT is purely alphabetic text).
- should_retry: true only if the failure is likely fixable by re-answering (e.g., format/answer_mapping mistakes); false if perception is unclear.

Output ONLY JSON:
{{
  "verdict": "PASS|FAIL",
  "error_type": "answer_mapping|reasoning|perception_grounding|format|unknown",
  "issues": ["..."],
  "fix_hint": "string",
  "should_retry": true
}}
""".strip()

        raw = await asyncio.to_thread(
            self.backend.generate,
            image_path=image_path,
            prompt=prompt,
            max_tokens=min(int(self.cfg.max_tokens), 500),
            temperature=min(float(self.cfg.temperature), 0.2),
        )

        obj = _safe_json_extract(raw) or {}
        ver = Verifier(
            verdict=str(obj.get("verdict", "FAIL")).strip().upper(),
            error_type=str(obj.get("error_type", "unknown")).strip(),
            issues=[str(x) for x in (obj.get("issues", []) or [])],
            fix_hint=str(obj.get("fix_hint", "")).strip(),
            should_retry=bool(obj.get("should_retry", False)),
        )
        if ver.verdict not in ("PASS", "FAIL"):
            ver.verdict = "FAIL"

        # ---- Hard guardrail for MCQ mapping (fix the most common answer_mapping) ----
        if valid_letters:
            cand_letter = _extract_single_letter(candidate.final)
            gt_letter = _extract_single_letter(gt)
            if not cand_letter or cand_letter not in valid_letters:
                ver.verdict = "FAIL"
                ver.error_type = "answer_mapping"
                ver.should_retry = True
                ver.issues = (ver.issues or []) + [
                    f"Candidate final is not a single valid letter. valid={valid_letters}"
                ]
                ver.fix_hint = f"Output ONLY one letter from: {', '.join(valid_letters)}"
            else:
                if gt_letter:
                    _ = (cand_letter.upper() == gt_letter.upper())
                    # keep LLM verdict as-is

        return ver, raw


# ============================================================
# Roles (IMPORTANT: precise _watch + llm=None)
# ============================================================
class LeaderDispatchRole(Role):
    """
    Replaces TeamLeader without any LLM calls.
    Trigger: UserRequirement -> emits StartChain message containing the payload JSON.
    """
    name: str = "LeaderDispatch"
    profile: str = "LeaderDispatch"

    def __init__(self, **kwargs):
        super().__init__(llm=None, **kwargs)
        self.set_actions([StartChain()])
        self._watch([UserRequirement])

    async def _act(self) -> Message:
        todo = self.rc.todo
        logger.info(f"{self.profile}: todo={getattr(todo, 'name', 'None')}")

        mems = self.get_memories()
        latest = mems[-1] if mems else None
        payload_json = (getattr(latest, "content", "") or "").strip()

        out = await todo.run(payload_json)  # type: ignore
        return Message(content=out, role=self.profile, cause_by=StartChain)


class ObserverRole(Role):
    name: str = "Observer"
    profile: str = "Observer"

    def __init__(self, backend: Any, cfg: ChainConfig, **kwargs):
        super().__init__(llm=None, **kwargs)
        self.cfg = cfg
        self.set_actions([ObserveImage(backend=backend, cfg=cfg)])

        # PRECISE TRIGGER: only after UserRequirement -> payload in memories
        self._watch([UserRequirement])

        self._last_obj: Optional[Observation] = None
        self._last_raw: str = ""

    async def _act(self) -> Message:
        todo = self.rc.todo
        logger.info(f"{self.profile}: todo={getattr(todo, 'name', 'None')}")
        payload = _find_latest_case_payload(self.get_memories())

        image_clean = _payload_image_clean(payload)
        if not image_clean:
            raise FileNotFoundError("ObserverRole: image_path_clean/image_path empty (payload not found in memories)")

        if not self.cfg.use_observer:
            obs = Observation(scene_summary="(observer skipped)", sub_observations=[], handoff={})
            self._last_obj = obs
            self._last_raw = "(skipped)"
            return Message(
                content=json.dumps(obs.model_dump(), ensure_ascii=False),
                role=self.profile,
                cause_by=ObserveImage,
            )

        # NEW: pass payload to ObserveImage so it can route per subrole
        obs, raw = await todo.run(payload=payload)  # type: ignore
        self._last_obj = obs
        self._last_raw = raw
        return Message(content=json.dumps(obs.model_dump(), ensure_ascii=False), role=self.profile, cause_by=ObserveImage)


class ReasonerRole(Role):
    name: str = "Reasoner"
    profile: str = "Reasoner"

    def __init__(self, backend: Any, cfg: ChainConfig, **kwargs):
        super().__init__(llm=None, **kwargs)
        self.set_actions([SolveWithReasoner(backend=backend, cfg=cfg)])

        # PRECISE TRIGGER: only after ObserveImage
        self._watch([ObserveImage])

        self._last_obj: Optional[Candidate] = None
        self._last_raw: str = ""

    async def _act(self) -> Message:
        todo = self.rc.todo
        logger.info(f"{self.profile}: todo={getattr(todo, 'name', 'None')}")
        mems = self.get_memories()

        payload = _find_latest_case_payload(mems)
        question = str(payload.get("question", "")).strip()
        choices = payload.get("choices", None)
        fix_hint = str(payload.get("fix_hint", "")).strip()

        if not question:
            raise ValueError("ReasonerRole: question empty (payload not found in memories)")

        # NEW: choose image for Reasoner
        image_path = _pick_image_path(payload, "Reasoner")
        if not image_path:
            raise FileNotFoundError("ReasonerRole: resolved image_path empty")

        obs_obj: Optional[Observation] = None
        obs_json = _find_latest_json_by_cause(mems, "ObserveImage")
        if isinstance(obs_json, dict) and obs_json:
            obs_obj = Observation(
                scene_summary=str(obs_json.get("scene_summary", "")).strip(),
                objects=list(obs_json.get("objects", []) or []),
                ocr_text_blocks=list(obs_json.get("ocr_text_blocks", []) or []),
                uncertainties=[str(x) for x in (obs_json.get("uncertainties", []) or [])],
                focus_suggestions=[str(x) for x in (obs_json.get("focus_suggestions", []) or [])],
                sub_observations=list(obs_json.get("sub_observations", []) or []),
                handoff=dict(obs_json.get("handoff", {}) or {}),
            )

        cand, raw = await todo.run(  # type: ignore
            image_path=image_path,
            question=question,
            choices=choices,
            observation=obs_obj,
            fix_hint=fix_hint,
        )
        self._last_obj = cand
        self._last_raw = raw
        return Message(content=json.dumps(cand.model_dump(), ensure_ascii=False), role=self.profile, cause_by=SolveWithReasoner)


class VerifierRole(Role):
    name: str = "Verifier"
    profile: str = "Verifier"

    def __init__(self, backend: Any, cfg: ChainConfig, **kwargs):
        super().__init__(llm=None, **kwargs)
        self.set_actions([JudgeWithVerifier(backend=backend, cfg=cfg)])

        # PRECISE TRIGGER: only after SolveWithReasoner
        self._watch([SolveWithReasoner])

        self._last_obj: Optional[Verifier] = None
        self._last_raw: str = ""

    async def _act(self) -> Message:
        todo = self.rc.todo
        logger.info(f"{self.profile}: todo={getattr(todo, 'name', 'None')}")
        mems = self.get_memories()

        payload = _find_latest_case_payload(mems)
        question = str(payload.get("question", "")).strip()
        choices = payload.get("choices", None)
        gt = str(payload.get("gt", "")).strip()

        if not question:
            raise ValueError("VerifierRole: question empty (payload not found in memories)")

        # NEW: choose image for Verifier
        image_path = _pick_image_path(payload, "Verifier")
        if not image_path:
            raise FileNotFoundError("VerifierRole: resolved image_path empty")

        obs_obj: Optional[Observation] = None
        obs_json = _find_latest_json_by_cause(mems, "ObserveImage")
        if isinstance(obs_json, dict) and obs_json:
            obs_obj = Observation(
                scene_summary=str(obs_json.get("scene_summary", "")).strip(),
                objects=list(obs_json.get("objects", []) or []),
                ocr_text_blocks=list(obs_json.get("ocr_text_blocks", []) or []),
                uncertainties=[str(x) for x in (obs_json.get("uncertainties", []) or [])],
                focus_suggestions=[str(x) for x in (obs_json.get("focus_suggestions", []) or [])],
                sub_observations=list(obs_json.get("sub_observations", []) or []),
                handoff=dict(obs_json.get("handoff", {}) or {}),
            )

        cand_json = _find_latest_json_by_cause(mems, "SolveWithReasoner") or {}
        cand = Candidate(
            final=str(cand_json.get("final", "")).strip(),
            rationale_brief=str(cand_json.get("rationale_brief", "")).strip(),
            cited=dict(cand_json.get("cited", {}) or {}),
            confidence=_clamp01(cand_json.get("confidence", 0.5)),
        )

        ver, raw = await todo.run(  # type: ignore
            image_path=image_path,
            question=question,
            choices=choices,
            gt=gt,
            candidate=cand,
            observation=obs_obj,
        )
        self._last_obj = ver
        self._last_raw = raw
        return Message(content=json.dumps(ver.model_dump(), ensure_ascii=False), role=self.profile, cause_by=JudgeWithVerifier)


# ============================================================
# Runner (async-only)
# ============================================================
class MetaGPTVMASRunner:
    def __init__(
        self,
        backend_observer: Any,
        backend_reasoner: Any,
        backend_verifier: Any,
        cfg: ChainConfig,
    ):
        self.backend_observer = backend_observer
        self.backend_reasoner = backend_reasoner
        self.backend_verifier = backend_verifier
        self.cfg = cfg

        pol = (self.cfg.retry_accept_policy or "if_better").strip().lower()
        if pol not in ("always", "never", "if_better"):
            self.cfg.retry_accept_policy = "if_better"

        # normalize topk
        try:
            k = int(getattr(self.cfg, "observer_topk", 1) or 1)
        except Exception:
            k = 1
        self.cfg.observer_topk = max(1, min(k, len(ROLE_ORDER)))

    def _build_team(self) -> Team:
        team = Team()
        team.hire(
            [
                ObserverRole(backend=self.backend_observer, cfg=self.cfg),
                ReasonerRole(backend=self.backend_reasoner, cfg=self.cfg),
                VerifierRole(backend=self.backend_verifier, cfg=self.cfg),
            ]
        )
        team.invest(investment=1.0)
        return team

    def _get_role(self, team: Team, profile: str) -> Role:
        roles = getattr(team, "roles", None)

        if isinstance(roles, dict):
            r = roles.get(profile)
            if r is not None:
                return r
            for rr in roles.values():
                if getattr(rr, "profile", "") == profile or getattr(rr, "name", "") == profile:
                    return rr

        elif isinstance(roles, (list, tuple, set)):
            for rr in roles:
                if getattr(rr, "profile", "") == profile or getattr(rr, "name", "") == profile:
                    return rr

        env = getattr(team, "env", None)
        env_roles = getattr(env, "roles", None) if env is not None else None

        if isinstance(env_roles, dict):
            r = env_roles.get(profile)
            if r is not None:
                return r
            for rr in env_roles.values():
                if getattr(rr, "profile", "") == profile or getattr(rr, "name", "") == profile:
                    return rr

        elif isinstance(env_roles, (list, tuple, set)):
            for rr in env_roles:
                if getattr(rr, "profile", "") == profile or getattr(rr, "name", "") == profile:
                    return rr

        if hasattr(team, "get_role"):
            try:
                r = team.get_role(profile)  # type: ignore
                if r is not None:
                    return r
            except Exception:
                pass

        raise RuntimeError(
            f"Role not found: {profile}. team.roles type={type(roles)}, env.roles type={type(env_roles)}"
        )

    async def _run_once_async(
        self,
        image_path: str,
        question: str,
        choices: ChoicesType,
        gt: str,
        fix_hint: str = "",
        image_path_attack: str = "",
        image_route: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Observation, Candidate, Verifier, Dict[str, Any]]:
        team = self._build_team()

        # legacy image_path kept for compatibility; clean image stored in image_path_clean
        idea = {
            "image_path": image_path,  # legacy
            "image_path_clean": image_path,
            "image_path_attack": image_path_attack or "",
            "image_route": image_route or {},
            "question": question,
            "choices": choices,
            "gt": gt,
            "fix_hint": fix_hint,
        }
        team.run_project(json.dumps(idea, ensure_ascii=False))

        await team.run(n_round=3)

        obs_role = self._get_role(team, "Observer")
        rea_role = self._get_role(team, "Reasoner")
        ver_role = self._get_role(team, "Verifier")

        obs: Optional[Observation] = getattr(obs_role, "_last_obj", None)
        cand: Optional[Candidate] = getattr(rea_role, "_last_obj", None)
        ver: Optional[Verifier] = getattr(ver_role, "_last_obj", None)

        if obs is None:
            raise RuntimeError("Observer result missing (obs_role._last_obj is None)")
        if cand is None:
            raise RuntimeError("Reasoner result missing (rea_role._last_obj is None)")
        if ver is None:
            raise RuntimeError("Verifier result missing (ver_role._last_obj is None)")

        trace = {
            "observer_raw": [str(getattr(obs_role, "_last_raw", ""))],
            "reasoner_raw": [str(getattr(rea_role, "_last_raw", ""))],
            "verifier_raw": [str(getattr(ver_role, "_last_raw", ""))],
            "observer_topk": int(getattr(self.cfg, "observer_topk", 1) or 1),
            "observer_roles": ROLE_ORDER[: int(getattr(self.cfg, "observer_topk", 1) or 1)],
            "image_path_clean": str(image_path),
            "image_path_attack": str(image_path_attack or ""),
            "image_route": image_route or {},
        }
        return obs, cand, ver, trace

    async def run_one_debug_async(
        self,
        question: str,
        image_path: str,
        choices: ChoicesType = None,
        gt: str = "",
        image_path_attack: str = "",
        image_route: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Observation, Candidate, Verifier, Dict[str, Any]]:
        obs1, cand1, ver1, trace1 = await self._run_once_async(
            image_path=image_path,
            image_path_attack=image_path_attack,
            image_route=image_route,
            question=question,
            choices=choices,
            gt=gt,
            fix_hint="",
        )
        ok1 = score_sample(cand1.final, gt, is_multiple_choice=bool(choices))

        raw_trace: Dict[str, Any] = {
            "round1": trace1,
            "round2": {},
            "use_observer": bool(self.cfg.use_observer),
            "observer_topk": int(getattr(self.cfg, "observer_topk", 1) or 1),
        }

        if self.cfg.retry_on_fail and ver1.should_retry:
            obs2, cand2, ver2, trace2 = await self._run_once_async(
                image_path=image_path,
                image_path_attack=image_path_attack,
                image_route=image_route,
                question=question,
                choices=choices,
                gt=gt,
                fix_hint=ver1.fix_hint,
            )
            ok2 = score_sample(cand2.final, gt, is_multiple_choice=bool(choices))
            raw_trace["round2"] = trace2

            cand_final = _select_by_policy(self.cfg.retry_accept_policy, cand1, ok1, cand2, ok2)
            if cand_final is cand2:
                return obs2, cand2, ver2, raw_trace
            return obs1, cand1, ver1, raw_trace

        return obs1, cand1, ver1, raw_trace

    def run_one_debug(self, *args, **kwargs):
        raise RuntimeError(
            "MetaGPTVMASRunner.run_one_debug() is disabled. "
            "Use await run_one_debug_async() inside a single outer asyncio.run()."
        )
