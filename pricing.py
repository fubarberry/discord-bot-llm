# pricing.py
from dataclasses import dataclass
from datetime import date, datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelPricing:
    """Official Paid Tier standard pricing rates (USD per 1M tokens) and grounding fees."""
    model_key: str
    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float = 0.0
    audio_input_per_1m: Optional[float] = None
    image_output_per_1m: Optional[float] = None
    long_context_threshold: Optional[int] = None
    long_input_per_1m: Optional[float] = None
    long_output_per_1m: Optional[float] = None
    long_cached_input_per_1m: Optional[float] = None
    grounding_billing_mode: str = "per_query"  # "per_query", "per_prompt", or "none"
    grounding_rate_per_1k: float = 14.0
    default_image_output_tokens: Optional[Dict[str, int]] = None
    is_free_tier_only: bool = False


_PROMO_3X_FLASH_CUTOVER = date(2027, 1, 1)

_GEMINI_38_36_FLASH_PROMO_RATE = {
    "input_per_1m": 0.75,
    "output_per_1m": 3.75,
    "cached_input_per_1m": 0.075,
}
_GEMINI_38_36_FLASH_STANDARD_RATE = {
    "input_per_1m": 1.50,
    "output_per_1m": 7.50,
    "cached_input_per_1m": 0.15,
}

# Verified official Gemini Developer API Paid Tier standard rates (as of Dec 2026)
GEMINI_MODEL_PRICING: Dict[str, ModelPricing] = {
    # Chat / Multimodal models
    "gemini-4-carbon": ModelPricing(
        model_key="gemini-4-carbon",
        input_per_1m=4.00,
        output_per_1m=20.00,
        cached_input_per_1m=0.20,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-4-argon": ModelPricing(
        model_key="gemini-4-argon",
        input_per_1m=4.00,
        output_per_1m=20.00,
        cached_input_per_1m=0.20,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-4-neon": ModelPricing(
        model_key="gemini-4-neon",
        input_per_1m=3.00,
        output_per_1m=15.00,
        cached_input_per_1m=0.15,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-helium": ModelPricing(
        model_key="gemini-helium",
        input_per_1m=1.50,
        output_per_1m=7.50,
        cached_input_per_1m=0.075,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-4-hydrogen": ModelPricing(
        model_key="gemini-4-hydrogen",
        input_per_1m=1.50,
        output_per_1m=7.50,
        cached_input_per_1m=0.075,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.8-flash": ModelPricing(
        model_key="gemini-3.8-flash",
        input_per_1m=0.75,
        output_per_1m=3.75,
        cached_input_per_1m=0.075,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.6-flash": ModelPricing(
        model_key="gemini-3.6-flash",
        input_per_1m=0.75,
        output_per_1m=3.75,
        cached_input_per_1m=0.075,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        model_key="gemini-3.5-flash-lite",
        input_per_1m=0.30,
        output_per_1m=2.50,
        cached_input_per_1m=0.03,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.1-pro-preview": ModelPricing(
        model_key="gemini-3.1-pro-preview",
        input_per_1m=2.00,
        output_per_1m=12.00,
        cached_input_per_1m=0.20,
        long_context_threshold=200_000,
        long_input_per_1m=4.00,
        long_output_per_1m=18.00,
        long_cached_input_per_1m=0.40,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.1-pro": ModelPricing(
        model_key="gemini-3.1-pro",
        input_per_1m=2.00,
        output_per_1m=12.00,
        cached_input_per_1m=0.20,
        long_context_threshold=200_000,
        long_input_per_1m=4.00,
        long_output_per_1m=18.00,
        long_cached_input_per_1m=0.40,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3.1-flash-lite": ModelPricing(
        model_key="gemini-3.1-flash-lite",
        input_per_1m=0.25,
        audio_input_per_1m=0.50,
        output_per_1m=1.50,
        cached_input_per_1m=0.025,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3-flash-preview": ModelPricing(
        model_key="gemini-3-flash-preview",
        input_per_1m=0.50,
        audio_input_per_1m=1.00,
        output_per_1m=3.00,
        cached_input_per_1m=0.05,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-3-flash": ModelPricing(
        model_key="gemini-3-flash",
        input_per_1m=0.50,
        audio_input_per_1m=1.00,
        output_per_1m=3.00,
        cached_input_per_1m=0.05,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
    ),
    "gemini-2.5-pro": ModelPricing(
        model_key="gemini-2.5-pro",
        input_per_1m=1.25,
        output_per_1m=10.00,
        cached_input_per_1m=0.125,
        long_context_threshold=200_000,
        long_input_per_1m=2.50,
        long_output_per_1m=15.00,
        long_cached_input_per_1m=0.25,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
    ),
    "gemini-2.5-flash": ModelPricing(
        model_key="gemini-2.5-flash",
        input_per_1m=0.30,
        audio_input_per_1m=1.00,
        output_per_1m=2.50,
        cached_input_per_1m=0.03,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
    ),
    "gemini-2.5-flash-lite": ModelPricing(
        model_key="gemini-2.5-flash-lite",
        input_per_1m=0.10,
        audio_input_per_1m=0.30,
        output_per_1m=0.40,
        cached_input_per_1m=0.01,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
    ),
    "gemini-2.0-flash": ModelPricing(
        model_key="gemini-2.0-flash",
        input_per_1m=0.10,
        output_per_1m=0.40,
        cached_input_per_1m=0.025,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
    ),
    "gemini-2.0-flash-lite": ModelPricing(
        model_key="gemini-2.0-flash-lite",
        input_per_1m=0.075,
        output_per_1m=0.30,
        cached_input_per_1m=0.00,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
    ),
    "gemma-4": ModelPricing(
        model_key="gemma-4",
        input_per_1m=0.0,
        output_per_1m=0.0,
        cached_input_per_1m=0.0,
        grounding_billing_mode="none",
        grounding_rate_per_1k=0.0,
        is_free_tier_only=True,
    ),
    # Decision models (zero output tokens)
    "gemini-decision-1": ModelPricing(
        model_key="gemini-decision-1",
        input_per_1m=0.10,
        output_per_1m=0.0,
        cached_input_per_1m=0.0,
        grounding_billing_mode="none",
        grounding_rate_per_1k=0.0,
    ),
    "gemini-decision-2": ModelPricing(
        model_key="gemini-decision-2",
        input_per_1m=0.10,
        output_per_1m=0.0,
        cached_input_per_1m=0.0,
        grounding_billing_mode="none",
        grounding_rate_per_1k=0.0,
    ),
    # Image generation / editing models
    "gemini-nano-banana-3": ModelPricing(
        model_key="gemini-nano-banana-3",
        input_per_1m=1.50,
        output_per_1m=7.50,
        image_output_per_1m=30.00,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
        default_image_output_tokens={"1K": 1120, "2K": 1680, "4K": 3780, "8K": 11340},
    ),
    "gemini-nano-banana-2.1": ModelPricing(
        model_key="gemini-nano-banana-2.1",
        input_per_1m=1.50,
        output_per_1m=7.50,
        image_output_per_1m=30.00,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
        default_image_output_tokens={"1K": 1120, "2K": 1680, "4K": 3780},
    ),
    "gemini-3.1-flash-image": ModelPricing(
        model_key="gemini-3.1-flash-image",
        input_per_1m=0.50,
        output_per_1m=3.00,
        image_output_per_1m=60.00,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
        default_image_output_tokens={"0.5K": 747, "1K": 1120, "2K": 1680, "4K": 2520},
    ),
    "gemini-3.1-flash-lite-image": ModelPricing(
        model_key="gemini-3.1-flash-lite-image",
        input_per_1m=0.25,
        output_per_1m=1.50,
        image_output_per_1m=30.00,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
        default_image_output_tokens={"1K": 1120},
    ),
    "gemini-3-pro-image": ModelPricing(
        model_key="gemini-3-pro-image",
        input_per_1m=2.00,
        output_per_1m=12.00,
        image_output_per_1m=120.00,
        grounding_billing_mode="per_query",
        grounding_rate_per_1k=14.0,
        default_image_output_tokens={"1K": 1120, "2K": 1120, "4K": 2000},
    ),
    "gemini-2.5-flash-image": ModelPricing(
        model_key="gemini-2.5-flash-image",
        input_per_1m=0.30,
        output_per_1m=2.50,
        image_output_per_1m=30.00,
        grounding_billing_mode="per_prompt",
        grounding_rate_per_1k=35.0,
        default_image_output_tokens={"1K": 1290},
    ),
}

_TRAILING_TAG_RE = re.compile(
    r"(?:-(?:latest|exp|preview|\d{3}|\d{8}|\d{2}-\d{4}|\d{2}-\d{2}))+$",
    re.IGNORECASE,
)


def normalize_model_name(model_name: Optional[str]) -> str:
    """Normalizes a model identifier by trimming whitespace, stripping 'models/', and lowercasing."""
    clean = (model_name or "").strip()
    if clean.lower().startswith("models/"):
        clean = clean[len("models/"):]
    return clean.lower()


def _apply_date_rates(pricing: ModelPricing, effective_date: date) -> ModelPricing:
    """Applies date-aware promotional/standard rate transitions where applicable."""
    if pricing.model_key in ("gemini-3.8-flash", "gemini-3.6-flash"):
        rates = (
            _GEMINI_38_36_FLASH_PROMO_RATE
            if effective_date < _PROMO_3X_FLASH_CUTOVER
            else _GEMINI_38_36_FLASH_STANDARD_RATE
        )
        return ModelPricing(
            model_key=pricing.model_key,
            input_per_1m=rates["input_per_1m"],
            output_per_1m=rates["output_per_1m"],
            cached_input_per_1m=rates["cached_input_per_1m"],
            audio_input_per_1m=pricing.audio_input_per_1m,
            image_output_per_1m=pricing.image_output_per_1m,
            long_context_threshold=pricing.long_context_threshold,
            long_input_per_1m=pricing.long_input_per_1m,
            long_output_per_1m=pricing.long_output_per_1m,
            long_cached_input_per_1m=pricing.long_cached_input_per_1m,
            grounding_billing_mode=pricing.grounding_billing_mode,
            grounding_rate_per_1k=pricing.grounding_rate_per_1k,
            default_image_output_tokens=pricing.default_image_output_tokens,
            is_free_tier_only=pricing.is_free_tier_only,
        )
    return pricing


def _specificity_ok(candidate_name: str, matched_key: str) -> bool:
    """Guards prefix fallback so variant suffixes never collapse to mismatched base models."""
    if "-lite" in candidate_name and "-lite" not in matched_key:
        return False
    if "-image" in candidate_name and "-image" not in matched_key:
        return False
    if "-pro" in candidate_name and "-flash" in matched_key:
        return False
    return True


def get_model_pricing(
    model_name: Optional[str],
    provider: str = "GEMINI",
    as_of_date: Optional[date] = None,
) -> Optional[ModelPricing]:
    """
    Looks up pricing rates for a model.
    Non-GEMINI providers (e.g. LM Studio) return a zero-cost local ModelPricing entry.
    Unknown custom Gemini models return None.
    """
    clean = normalize_model_name(model_name)
    if (provider or "GEMINI").upper() != "GEMINI":
        return ModelPricing(
            model_key=clean or "local-model",
            input_per_1m=0.0,
            output_per_1m=0.0,
            cached_input_per_1m=0.0,
            grounding_billing_mode="none",
            grounding_rate_per_1k=0.0,
        )

    if not clean:
        return None

    effective_date = as_of_date or datetime.now(timezone.utc).date()

    # 1. Exact match
    exact = GEMINI_MODEL_PRICING.get(clean)
    if exact is not None:
        return _apply_date_rates(exact, effective_date)

    # 2. Strip trailing version/release tags and check exact match
    stripped = _TRAILING_TAG_RE.sub("", clean)
    if stripped and stripped != clean:
        exact_stripped = GEMINI_MODEL_PRICING.get(stripped)
        if exact_stripped is not None:
            return _apply_date_rates(exact_stripped, effective_date)

    # 3. Longest-prefix boundary match with specificity guards
    for key in sorted(GEMINI_MODEL_PRICING.keys(), key=len, reverse=True):
        if clean == key or clean.startswith(key + "-"):
            if _specificity_ok(clean, key):
                return _apply_date_rates(GEMINI_MODEL_PRICING[key], effective_date)
        if stripped and stripped != clean and (stripped == key or stripped.startswith(key + "-")):
            if _specificity_ok(stripped, key):
                return _apply_date_rates(GEMINI_MODEL_PRICING[key], effective_date)

    return None


def _safe_int(val: Any) -> Optional[int]:
    """Returns a non-negative int if val is a real int (not bool/MagicMock) or integral float."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float) and val.is_integer() and val >= 0:
        return int(val)
    return None


def _get_field(obj: Any, *names: str) -> Any:
    """Safely fetches the first matching key (for dicts) or attribute (for objects)."""
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return None


def _normalize_modality_name(mod: Any) -> str:
    """Converts enum or string modality values into uppercase names like 'TEXT', 'IMAGE'."""
    if mod is None:
        return ""
    raw = getattr(mod, "value", None)
    if not isinstance(raw, str):
        raw = getattr(mod, "name", None)
    if not isinstance(raw, str):
        raw = str(mod)
    cleaned = raw.strip()
    if "." in cleaned:
        cleaned = cleaned.rsplit(".", 1)[-1]
    return cleaned.upper()


def _extract_modality_map(details: Any) -> Dict[str, int]:
    """Parses a modality token list (dicts or SDK objects) into {MODALITY: int_tokens}."""
    if not isinstance(details, (list, tuple)):
        return {}
    result: Dict[str, int] = {}
    for item in details:
        if item is None:
            continue
        mod_raw = _get_field(item, "modality")
        count = _safe_int(_get_field(item, "token_count", "tokenCount", "tokens"))
        if count is None:
            continue
        mod_name = _normalize_modality_name(mod_raw)
        if not mod_name:
            continue
        result[mod_name] = result.get(mod_name, 0) + count
    return result


def extract_usage_from_gemini_response(response_obj: Any) -> Optional[Dict[str, Any]]:
    """
    Extracts normalized token usage from a Gemini SDK response/chunk, raw UsageMetadata object,
    REST generateContent response dict, or raw usageMetadata dict.
    Returns None if no valid numeric token counts or modality details exist (safe against MagicMock).
    """
    if response_obj is None:
        return None

    usage_obj: Any = response_obj
    if isinstance(response_obj, dict):
        if "usageMetadata" in response_obj or "usage_metadata" in response_obj:
            usage_obj = response_obj.get("usageMetadata") or response_obj.get("usage_metadata")
    else:
        nested = getattr(response_obj, "usage_metadata", None)
        if nested is not None:
            usage_obj = nested

    if usage_obj is None:
        return None

    prompt_tokens = _safe_int(_get_field(usage_obj, "prompt_token_count", "promptTokenCount"))
    cached_tokens = _safe_int(_get_field(usage_obj, "cached_content_token_count", "cachedContentTokenCount"))
    tool_use_prompt_tokens = _safe_int(
        _get_field(usage_obj, "tool_use_prompt_token_count", "toolUsePromptTokenCount")
    )
    candidates_tokens = _safe_int(_get_field(usage_obj, "candidates_token_count", "candidatesTokenCount"))
    thoughts_tokens = _safe_int(_get_field(usage_obj, "thoughts_token_count", "thoughtsTokenCount"))
    total_tokens = _safe_int(_get_field(usage_obj, "total_token_count", "totalTokenCount"))

    prompt_mod = _extract_modality_map(_get_field(usage_obj, "prompt_tokens_details", "promptTokensDetails"))
    cached_mod = _extract_modality_map(_get_field(usage_obj, "cache_tokens_details", "cacheTokensDetails"))
    candidates_mod = _extract_modality_map(
        _get_field(usage_obj, "candidates_tokens_details", "candidatesTokensDetails")
    )
    tool_use_mod = _extract_modality_map(
        _get_field(usage_obj, "tool_use_prompt_tokens_details", "toolUsePromptTokensDetails")
    )

    has_scalar = any(
        v is not None
        for v in (
            prompt_tokens,
            cached_tokens,
            tool_use_prompt_tokens,
            candidates_tokens,
            thoughts_tokens,
            total_tokens,
        )
    )
    if not has_scalar and not prompt_mod and not cached_mod and not candidates_mod and not tool_use_mod:
        return None

    p_tok = prompt_tokens if prompt_tokens is not None else sum(prompt_mod.values())
    c_tok = cached_tokens if cached_tokens is not None else sum(cached_mod.values())
    t_tok = tool_use_prompt_tokens if tool_use_prompt_tokens is not None else sum(tool_use_mod.values())
    cand_tok = candidates_tokens if candidates_tokens is not None else sum(candidates_mod.values())
    th_tok = thoughts_tokens if thoughts_tokens is not None else 0
    tot_tok = total_tokens if total_tokens is not None else (p_tok + t_tok + cand_tok + th_tok)

    return {
        "prompt_tokens": p_tok,
        "cached_tokens": c_tok,
        "tool_use_prompt_tokens": t_tok,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": th_tok,
        "total_tokens": tot_tok,
        "prompt_tokens_by_modality": prompt_mod,
        "cached_tokens_by_modality": cached_mod,
        "candidates_tokens_by_modality": candidates_mod,
        "tool_use_prompt_tokens_by_modality": tool_use_mod,
    }


def extract_usage_from_decisions_response(data: Any) -> Optional[Dict[str, Any]]:
    """Extracts normalized token usage from a Gemini Decisions API JSON response dict."""
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None

    prompt_tokens = _safe_int(usage.get("total_input_tokens"))
    output_tokens = _safe_int(usage.get("total_output_tokens"))
    total_tokens = _safe_int(usage.get("total_tokens"))
    prompt_mod = _extract_modality_map(usage.get("input_tokens_by_modality"))

    if prompt_tokens is None and output_tokens is None and total_tokens is None and not prompt_mod:
        return None

    p_tok = prompt_tokens if prompt_tokens is not None else sum(prompt_mod.values())
    cand_tok = output_tokens if output_tokens is not None else 0
    tot_tok = total_tokens if total_tokens is not None else (p_tok + cand_tok)

    return {
        "prompt_tokens": p_tok,
        "cached_tokens": 0,
        "tool_use_prompt_tokens": 0,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": 0,
        "total_tokens": tot_tok,
        "prompt_tokens_by_modality": prompt_mod,
        "cached_tokens_by_modality": {},
        "candidates_tokens_by_modality": {},
    }


def extract_usage_from_openai_response(data: Any) -> Optional[Dict[str, Any]]:
    """Extracts normalized token usage from an OpenAI-compatible (LM Studio) JSON response dict."""
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None

    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    total_tokens = _safe_int(usage.get("total_tokens"))

    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    p_tok = prompt_tokens if prompt_tokens is not None else 0
    cand_tok = completion_tokens if completion_tokens is not None else 0
    tot_tok = total_tokens if total_tokens is not None else (p_tok + cand_tok)

    return {
        "prompt_tokens": p_tok,
        "cached_tokens": 0,
        "tool_use_prompt_tokens": 0,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": 0,
        "total_tokens": tot_tok,
        "prompt_tokens_by_modality": {},
        "cached_tokens_by_modality": {},
        "candidates_tokens_by_modality": {},
    }


def build_api_call_record(
    stage: str,
    provider: str,
    model: Optional[str],
    usage: Optional[Dict[str, Any]] = None,
    grounding_used: bool = False,
    grounding_method: Optional[str] = None,
    grounding_query_count: int = 0,
    image_generated: bool = False,
    image_size: Optional[str] = None,
    input_image_count: int = 0,
    input_audio_count: int = 0,
    input_video_count: int = 0,
    video_processing_mode: Optional[str] = None,
    media_duration_seconds: Optional[float] = None,
    fallback_used: bool = False,
) -> Dict[str, Any]:
    """Constructs a uniform API call usage record for cost aggregation."""
    dur_val: Optional[float] = None
    if isinstance(media_duration_seconds, (int, float)) and not isinstance(media_duration_seconds, bool):
        dur_val = max(0.0, float(media_duration_seconds))
    return {
        "stage": stage or "response",
        "provider": (provider or "GEMINI").upper(),
        "model": model or ("local-model" if (provider or "").upper() != "GEMINI" else "unknown"),
        "usage": usage,
        "grounding_used": bool(grounding_used),
        "grounding_method": grounding_method,
        "grounding_query_count": max(0, int(grounding_query_count or 0)),
        "image_generated": bool(image_generated),
        "image_size": image_size,
        "input_image_count": max(0, int(input_image_count or 0)),
        "input_audio_count": max(0, int(input_audio_count or 0)),
        "input_video_count": max(0, int(input_video_count or 0)),
        "video_processing_mode": str(video_processing_mode) if video_processing_mode else None,
        "media_duration_seconds": dur_val,
        "fallback_used": bool(fallback_used),
    }


def _reconcile_input_modalities(
    prompt_tokens: int,
    cached_tokens: int,
    prompt_mod: Dict[str, int],
    cached_mod: Dict[str, int],
) -> Tuple[int, int, int, int, bool]:
    """
    Reconciles prompt_tokens (which includes cached_tokens) and modality breakdowns into
    uncached (text, image, audio, video, has_modality_split) summing to max(0, prompt - cached).
    """
    uncached_total = max(0, prompt_tokens - cached_tokens)
    if not prompt_mod:
        return uncached_total, 0, 0, 0, False

    raw_text = _safe_int(prompt_mod.get("TEXT")) or 0
    raw_image = (_safe_int(prompt_mod.get("IMAGE")) or 0) + (_safe_int(prompt_mod.get("DOCUMENT")) or 0)
    raw_audio = _safe_int(prompt_mod.get("AUDIO")) or 0
    raw_video = _safe_int(prompt_mod.get("VIDEO")) or 0

    raw_sum = raw_text + raw_image + raw_audio + raw_video
    if raw_sum < prompt_tokens:
        raw_text += prompt_tokens - raw_sum

    if cached_tokens > 0:
        if cached_mod:
            c_text = _safe_int(cached_mod.get("TEXT")) or 0
            c_image = (_safe_int(cached_mod.get("IMAGE")) or 0) + (_safe_int(cached_mod.get("DOCUMENT")) or 0)
            c_audio = _safe_int(cached_mod.get("AUDIO")) or 0
            c_video = _safe_int(cached_mod.get("VIDEO")) or 0
            raw_text = max(0, raw_text - c_text)
            raw_image = max(0, raw_image - c_image)
            raw_audio = max(0, raw_audio - c_audio)
            raw_video = max(0, raw_video - c_video)
        else:
            rem_cache = cached_tokens
            deduct_text = min(raw_text, rem_cache)
            raw_text -= deduct_text
            rem_cache -= deduct_text
            if rem_cache > 0:
                deduct_img = min(raw_image, rem_cache)
                raw_image -= deduct_img
                rem_cache -= deduct_img
            if rem_cache > 0:
                deduct_vid = min(raw_video, rem_cache)
                raw_video -= deduct_vid
                rem_cache -= deduct_vid
            if rem_cache > 0:
                deduct_aud = min(raw_audio, rem_cache)
                raw_audio -= deduct_aud
                rem_cache -= deduct_aud

    # Normalize/clamp so the sum strictly matches uncached_total
    current_sum = raw_text + raw_image + raw_audio + raw_video
    if current_sum > uncached_total:
        excess = current_sum - uncached_total
        for bucket_name in ("text", "image", "video", "audio"):
            if excess <= 0:
                break
            if bucket_name == "text":
                take = min(raw_text, excess)
                raw_text -= take
                excess -= take
            elif bucket_name == "image":
                take = min(raw_image, excess)
                raw_image -= take
                excess -= take
            elif bucket_name == "video":
                take = min(raw_video, excess)
                raw_video -= take
                excess -= take
            elif bucket_name == "audio":
                take = min(raw_audio, excess)
                raw_audio -= take
                excess -= take
    elif current_sum < uncached_total:
        raw_text += uncached_total - current_sum

    return raw_text, raw_image, raw_audio, raw_video, True


def calculate_call_cost(
    call_record: Dict[str, Any],
    as_of_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Calculates itemized USD cost for a single API call record."""
    stage = call_record.get("stage") or "response"
    provider = (call_record.get("provider") or "GEMINI").upper()
    model = call_record.get("model") or ("local-model" if provider != "GEMINI" else "unknown")
    usage = call_record.get("usage") if isinstance(call_record.get("usage"), dict) else None
    grounding_used = bool(call_record.get("grounding_used"))
    grounding_method = call_record.get("grounding_method")
    grounding_query_count = _safe_int(call_record.get("grounding_query_count")) or 0
    image_generated = bool(call_record.get("image_generated"))
    image_size = call_record.get("image_size")
    input_image_count = _safe_int(call_record.get("input_image_count")) or 0
    input_audio_count = _safe_int(call_record.get("input_audio_count")) or 0
    input_video_count = _safe_int(call_record.get("input_video_count")) or 0
    video_processing_mode = call_record.get("video_processing_mode")
    raw_media_dur = call_record.get("media_duration_seconds")
    media_duration_seconds: Optional[float] = None
    if isinstance(raw_media_dur, (int, float)) and not isinstance(raw_media_dur, bool):
        media_duration_seconds = max(0.0, float(raw_media_dur))
    fallback_used = bool(call_record.get("fallback_used"))

    pricing = get_model_pricing(model, provider=provider, as_of_date=as_of_date)
    pricing_known = pricing is not None

    prompt_tokens = (_safe_int(usage.get("prompt_tokens")) or 0) if usage else 0
    cached_tokens = (_safe_int(usage.get("cached_tokens")) or 0) if usage else 0
    tool_use_prompt_tokens = (_safe_int(usage.get("tool_use_prompt_tokens")) or 0) if usage else 0
    candidates_tokens = (_safe_int(usage.get("candidates_tokens")) or 0) if usage else 0
    thoughts_tokens = (_safe_int(usage.get("thoughts_tokens")) or 0) if usage else 0

    prompt_mod = usage.get("prompt_tokens_by_modality") if usage and isinstance(usage.get("prompt_tokens_by_modality"), dict) else {}
    cached_mod = usage.get("cached_tokens_by_modality") if usage and isinstance(usage.get("cached_tokens_by_modality"), dict) else {}
    candidates_mod = usage.get("candidates_tokens_by_modality") if usage and isinstance(usage.get("candidates_tokens_by_modality"), dict) else {}
    tool_use_mod = usage.get("tool_use_prompt_tokens_by_modality") if usage and isinstance(usage.get("tool_use_prompt_tokens_by_modality"), dict) else {}

    in_text_tok, in_img_tok, in_aud_tok, in_vid_tok, has_modality_split = _reconcile_input_modalities(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        prompt_mod=prompt_mod,
        cached_mod=cached_mod,
    )

    is_estimated = False
    out_image_tokens = 0
    out_text_tokens = candidates_tokens
    if candidates_mod:
        mod_img = _safe_int(candidates_mod.get("IMAGE")) or 0
        out_image_tokens = mod_img
        if "TEXT" in candidates_mod:
            mod_text = _safe_int(candidates_mod.get("TEXT")) or 0
            out_text_tokens = mod_text + max(0, candidates_tokens - (mod_img + mod_text))
        else:
            out_text_tokens = max(0, candidates_tokens - mod_img)
    elif image_generated and pricing and pricing.default_image_output_tokens:
        size_key = (image_size or "1K").upper()
        default_tok = pricing.default_image_output_tokens.get(size_key) or pricing.default_image_output_tokens.get("1K") or 0
        if candidates_tokens > 0:
            out_image_tokens = min(candidates_tokens, default_tok)
            out_text_tokens = max(0, candidates_tokens - out_image_tokens)
        else:
            out_image_tokens = default_tok
            out_text_tokens = 0
        is_estimated = True

    long_context = bool(
        pricing
        and pricing.long_context_threshold
        and prompt_tokens > pricing.long_context_threshold
    )

    grounding_units = 0
    grounding_billing_mode = "none"
    grounding_rate_per_1k = 0.0

    input_text_cost = 0.0
    input_image_cost = 0.0
    input_audio_cost = 0.0
    input_video_cost = 0.0
    cached_input_cost = 0.0
    tool_use_prompt_cost = 0.0
    output_text_cost = 0.0
    thoughts_cost = 0.0
    output_image_cost = 0.0
    grounding_cost = 0.0

    if pricing is not None:
        if long_context:
            in_rate = pricing.long_input_per_1m if pricing.long_input_per_1m is not None else pricing.input_per_1m
            out_rate = pricing.long_output_per_1m if pricing.long_output_per_1m is not None else pricing.output_per_1m
            cache_rate = (
                pricing.long_cached_input_per_1m
                if pricing.long_cached_input_per_1m is not None
                else pricing.cached_input_per_1m
            )
        else:
            in_rate = pricing.input_per_1m
            out_rate = pricing.output_per_1m
            cache_rate = pricing.cached_input_per_1m

        audio_in_rate = pricing.audio_input_per_1m if pricing.audio_input_per_1m is not None else in_rate
        img_out_rate = pricing.image_output_per_1m if pricing.image_output_per_1m is not None else out_rate

        input_text_cost = (in_text_tok / 1_000_000.0) * in_rate
        input_image_cost = (in_img_tok / 1_000_000.0) * in_rate
        input_audio_cost = (in_aud_tok / 1_000_000.0) * audio_in_rate
        input_video_cost = (in_vid_tok / 1_000_000.0) * in_rate
        cached_input_cost = (cached_tokens / 1_000_000.0) * cache_rate
        tool_use_audio_tok = _safe_int(tool_use_mod.get("AUDIO")) or 0
        if tool_use_prompt_tokens > 0 and tool_use_audio_tok > 0 and audio_in_rate != in_rate:
            billed_audio_tu = min(tool_use_prompt_tokens, tool_use_audio_tok)
            billed_other_tu = max(0, tool_use_prompt_tokens - billed_audio_tu)
            tool_use_prompt_cost = (
                (billed_audio_tu / 1_000_000.0) * audio_in_rate
                + (billed_other_tu / 1_000_000.0) * in_rate
            )
        else:
            tool_use_prompt_cost = (tool_use_prompt_tokens / 1_000_000.0) * in_rate
        output_text_cost = (out_text_tokens / 1_000_000.0) * out_rate
        thoughts_cost = (thoughts_tokens / 1_000_000.0) * out_rate
        output_image_cost = (out_image_tokens / 1_000_000.0) * img_out_rate

        if grounding_used and grounding_method == "google" and pricing.grounding_billing_mode != "none":
            grounding_billing_mode = pricing.grounding_billing_mode
            grounding_rate_per_1k = pricing.grounding_rate_per_1k
            if pricing.grounding_billing_mode == "per_query":
                grounding_units = grounding_query_count if grounding_query_count > 0 else 1
                grounding_cost = grounding_units * (pricing.grounding_rate_per_1k / 1000.0)
            elif pricing.grounding_billing_mode == "per_prompt":
                grounding_units = 1
                grounding_cost = pricing.grounding_rate_per_1k / 1000.0

    total_cost = (
        input_text_cost
        + input_image_cost
        + input_audio_cost
        + input_video_cost
        + cached_input_cost
        + tool_use_prompt_cost
        + output_text_cost
        + thoughts_cost
        + output_image_cost
        + grounding_cost
    )

    return {
        "stage": stage,
        "provider": provider,
        "model": model,
        "pricing_known": pricing_known,
        "is_local": provider != "GEMINI",
        "is_free_tier_only": bool(pricing and pricing.is_free_tier_only),
        "long_context": long_context,
        "has_usage": usage is not None,
        "has_modality_split": has_modality_split,
        "is_estimated": is_estimated,
        "fallback_used": fallback_used,
        "image_generated": image_generated,
        "image_size": image_size,
        "input_image_count": input_image_count,
        "input_audio_count": input_audio_count,
        "input_video_count": input_video_count,
        "video_processing_mode": video_processing_mode,
        "media_duration_seconds": media_duration_seconds,
        "prompt_tokens": prompt_tokens,
        "input_text_tokens": in_text_tok,
        "input_image_tokens": in_img_tok,
        "input_audio_tokens": in_aud_tok,
        "input_video_tokens": in_vid_tok,
        "cached_tokens": cached_tokens,
        "tool_use_prompt_tokens": tool_use_prompt_tokens,
        "output_text_tokens": out_text_tokens,
        "output_image_tokens": out_image_tokens,
        "thoughts_tokens": thoughts_tokens,
        "input_text_cost": input_text_cost,
        "input_image_cost": input_image_cost,
        "input_audio_cost": input_audio_cost,
        "input_video_cost": input_video_cost,
        "cached_input_cost": cached_input_cost,
        "tool_use_prompt_cost": tool_use_prompt_cost,
        "output_text_cost": output_text_cost,
        "output_image_cost": output_image_cost,
        "thoughts_cost": thoughts_cost,
        "grounding_used": grounding_used,
        "grounding_method": grounding_method,
        "grounding_billing_mode": grounding_billing_mode,
        "grounding_units": grounding_units,
        "grounding_rate_per_1k": grounding_rate_per_1k,
        "grounding_cost": grounding_cost,
        "total_cost": total_cost,
    }


def _append_unique(items: List[str], value: Optional[str]) -> None:
    if value and value not in items:
        items.append(value)


def summarize_request_cost(
    api_calls: Optional[List[Dict[str, Any]]],
    as_of_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Aggregates itemized call costs into non-overlapping buckets summing cleanly to total_cost."""
    detailed_calls = [calculate_call_cost(c, as_of_date=as_of_date) for c in (api_calls or []) if isinstance(c, dict)]

    decision_models: List[str] = []
    decision_providers: List[str] = []
    decision_summary = {
        "call_count": 0,
        "models": decision_models,
        "provider": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "cached_tokens": 0,
        "cost": 0.0,
        "fallback_used": False,
        "has_unknown_rate": False,
    }

    search_agent_models: List[str] = []
    search_agent_summary = {
        "call_count": 0,
        "models": search_agent_models,
        "input_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "cached_tokens": 0,
        "cost": 0.0,
        "has_unknown_rate": False,
    }

    video_processing_modes: List[str] = []
    input_summary = {
        "text_tokens": 0,
        "text_cost": 0.0,
        "image_tokens": 0,
        "image_cost": 0.0,
        "audio_tokens": 0,
        "audio_cost": 0.0,
        "video_tokens": 0,
        "video_cost": 0.0,
        "other_media_tokens": 0,
        "other_media_cost": 0.0,
        "cached_tokens": 0,
        "cached_cost": 0.0,
        "tool_use_tokens": 0,
        "tool_use_cost": 0.0,
        "input_image_count": 0,
        "input_audio_count": 0,
        "input_video_count": 0,
        "video_processing_modes": video_processing_modes,
        "media_duration_seconds": 0.0,
        "has_modality_split": False,
        "total_tokens": 0,
        "total_cost": 0.0,
    }

    output_summary = {
        "text_tokens": 0,
        "text_cost": 0.0,
        "thoughts_tokens": 0,
        "thoughts_cost": 0.0,
        "total_tokens": 0,
        "total_cost": 0.0,
    }

    img_gen_models: List[str] = []
    img_gen_summary = {
        "used": False,
        "models": img_gen_models,
        "image_size": None,
        "output_image_tokens": 0,
        "output_image_cost": 0.0,
        "full_call_cost": 0.0,
        "is_estimated": False,
    }

    grounding_summary = {
        "google_used": False,
        "google_billing_mode": "none",
        "google_units": 0,
        "google_rate_per_1k": 0.0,
        "google_cost": 0.0,
        "search_agent_calls": 0,
        "search_agent_cost": 0.0,
        "total_cost": 0.0,
    }

    unknown_models: List[str] = []
    has_estimates = False
    has_usage_data = False
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_thoughts_tokens = 0
    total_cached_tokens = 0

    for c in detailed_calls:
        stage = c["stage"]
        total_cost += c["total_cost"]
        total_input_tokens += (
            c["input_text_tokens"]
            + c["input_image_tokens"]
            + c["input_audio_tokens"]
            + c["input_video_tokens"]
            + c["cached_tokens"]
            + c["tool_use_prompt_tokens"]
        )
        total_output_tokens += c["output_text_tokens"] + c["output_image_tokens"]
        total_thoughts_tokens += c["thoughts_tokens"]
        total_cached_tokens += c["cached_tokens"]

        if c["has_usage"]:
            has_usage_data = True
        if c["is_estimated"]:
            has_estimates = True
        if not c["pricing_known"]:
            _append_unique(unknown_models, c["model"])

        if stage == "decision":
            decision_summary["call_count"] += 1
            _append_unique(decision_models, c["model"])
            _append_unique(decision_providers, c["provider"])
            decision_summary["input_tokens"] += c["prompt_tokens"] + c["tool_use_prompt_tokens"]
            decision_summary["output_tokens"] += c["output_text_tokens"] + c["output_image_tokens"]
            decision_summary["thoughts_tokens"] += c["thoughts_tokens"]
            decision_summary["cached_tokens"] += c["cached_tokens"]
            decision_summary["cost"] += c["total_cost"]
            if c["fallback_used"]:
                decision_summary["fallback_used"] = True
            if not c["pricing_known"]:
                decision_summary["has_unknown_rate"] = True
        elif stage == "search_agent":
            search_agent_summary["call_count"] += 1
            _append_unique(search_agent_models, c["model"])
            search_agent_summary["input_tokens"] += c["prompt_tokens"] + c["tool_use_prompt_tokens"]
            search_agent_summary["output_tokens"] += c["output_text_tokens"] + c["output_image_tokens"]
            search_agent_summary["thoughts_tokens"] += c["thoughts_tokens"]
            search_agent_summary["cached_tokens"] += c["cached_tokens"]
            search_agent_summary["cost"] += c["total_cost"]
            if not c["pricing_known"]:
                search_agent_summary["has_unknown_rate"] = True
            grounding_summary["search_agent_calls"] += 1
            grounding_summary["search_agent_cost"] += c["total_cost"]
        else:
            # "response" or "image_generation"
            input_summary["text_tokens"] += c["input_text_tokens"]
            input_summary["text_cost"] += c["input_text_cost"]
            input_summary["image_tokens"] += c["input_image_tokens"]
            input_summary["image_cost"] += c["input_image_cost"]
            input_summary["audio_tokens"] += c["input_audio_tokens"]
            input_summary["audio_cost"] += c["input_audio_cost"]
            input_summary["video_tokens"] += c["input_video_tokens"]
            input_summary["video_cost"] += c["input_video_cost"]
            input_summary["other_media_tokens"] += c["input_audio_tokens"] + c["input_video_tokens"]
            input_summary["other_media_cost"] += c["input_audio_cost"] + c["input_video_cost"]
            input_summary["cached_tokens"] += c["cached_tokens"]
            input_summary["cached_cost"] += c["cached_input_cost"]
            input_summary["tool_use_tokens"] += c["tool_use_prompt_tokens"]
            input_summary["tool_use_cost"] += c["tool_use_prompt_cost"]
            input_summary["input_image_count"] += c["input_image_count"]
            input_summary["input_audio_count"] += c["input_audio_count"]
            input_summary["input_video_count"] += c["input_video_count"]
            if c.get("video_processing_mode"):
                _append_unique(video_processing_modes, c["video_processing_mode"])
            if c.get("media_duration_seconds"):
                input_summary["media_duration_seconds"] = max(
                    input_summary["media_duration_seconds"],
                    float(c["media_duration_seconds"]),
                )
            if c["has_modality_split"]:
                input_summary["has_modality_split"] = True

            output_summary["text_tokens"] += c["output_text_tokens"]
            output_summary["text_cost"] += c["output_text_cost"]
            output_summary["thoughts_tokens"] += c["thoughts_tokens"]
            output_summary["thoughts_cost"] += c["thoughts_cost"]

            if stage == "image_generation" or c["image_generated"]:
                img_gen_summary["used"] = True
                _append_unique(img_gen_models, c["model"])
                if c["image_size"]:
                    img_gen_summary["image_size"] = c["image_size"]
                img_gen_summary["output_image_tokens"] += c["output_image_tokens"]
                img_gen_summary["output_image_cost"] += c["output_image_cost"]
                img_gen_summary["full_call_cost"] += c["total_cost"]
                if c["is_estimated"]:
                    img_gen_summary["is_estimated"] = True

        if c["grounding_used"] and c["grounding_method"] == "google":
            grounding_summary["google_used"] = True
            if c["grounding_billing_mode"] != "none":
                grounding_summary["google_billing_mode"] = c["grounding_billing_mode"]
                grounding_summary["google_rate_per_1k"] = c["grounding_rate_per_1k"]
            grounding_summary["google_units"] += c["grounding_units"]
            grounding_summary["google_cost"] += c["grounding_cost"]

    if decision_providers:
        decision_summary["provider"] = decision_providers[-1]

    # Sum individual modality buckets (NOT other_media_*, to avoid double-counting audio/video)
    input_summary["total_tokens"] = (
        input_summary["text_tokens"]
        + input_summary["image_tokens"]
        + input_summary["audio_tokens"]
        + input_summary["video_tokens"]
        + input_summary["cached_tokens"]
        + input_summary["tool_use_tokens"]
    )
    input_summary["total_cost"] = (
        input_summary["text_cost"]
        + input_summary["image_cost"]
        + input_summary["audio_cost"]
        + input_summary["video_cost"]
        + input_summary["cached_cost"]
        + input_summary["tool_use_cost"]
    )

    output_summary["total_tokens"] = output_summary["text_tokens"] + output_summary["thoughts_tokens"]
    output_summary["total_cost"] = output_summary["text_cost"] + output_summary["thoughts_cost"]

    grounding_summary["total_cost"] = grounding_summary["google_cost"] + grounding_summary["search_agent_cost"]
    total_cost_without_grounding = max(0.0, total_cost - grounding_summary["google_cost"])

    is_local_only = bool(detailed_calls) and all(c["is_local"] for c in detailed_calls)

    return {
        "total_cost": total_cost,
        "total_cost_without_grounding": total_cost_without_grounding,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_thoughts_tokens": total_thoughts_tokens,
        "total_cached_tokens": total_cached_tokens,
        "total_tokens": total_input_tokens + total_output_tokens + total_thoughts_tokens,
        "decision": decision_summary,
        "search_agent": search_agent_summary,
        "input": input_summary,
        "output": output_summary,
        "image_generation": img_gen_summary,
        "grounding": grounding_summary,
        "unknown_models": unknown_models,
        "has_estimates": has_estimates,
        "has_usage_data": has_usage_data,
        "is_local_only": is_local_only,
        "calls": detailed_calls,
    }


def format_usd(amount: float) -> str:
    """Formats a USD cost cleanly without hiding tiny sub-cent amounts as $0.00."""
    if amount <= 0:
        return "$0.00"
    if amount < 0.000001:
        return "<$0.000001"
    if amount < 0.001:
        return f"${amount:.6f}"
    if amount < 10.0:
        return f"${amount:.4f}"
    return f"${amount:.2f}"
