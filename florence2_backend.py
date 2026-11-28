from __future__ import annotations

import re
from typing import Any, Callable

from PIL import Image

DEFAULT_FLORENCE_MODEL = "microsoft/Florence-2-large"

_STOP_WORDS_EN = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "from", "by", "into", "onto", "over", "under", "above", "below",
    "near", "next", "beside", "behind", "front", "left", "right", "top",
    "bottom", "center", "middle", "side", "view", "scene", "image", "photo",
    "photograph", "picture", "shot", "showing", "shows", "depicting", "wearing",
    "holding", "standing", "sitting", "walking", "looking", "there", "is", "are",
    "was", "were", "be", "been", "being", "has", "have", "had", "it", "its",
    "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs",
    "this", "that", "these", "those", "some", "many", "few", "each", "other",
    "another", "very", "more", "most", "also", "just", "background",
    "foreground", "area", "part", "thing", "stuff", "kind", "type", "style",
}

_TRAILING_MODIFIERS_EN = {
    "old", "new", "young", "big", "small", "large", "little", "long", "short",
    "tall", "high", "low", "dark", "light", "bright", "dim", "soft", "hard",
    "weathered", "worn", "broken", "clean", "dirty", "empty", "full", "open",
    "closed", "nice", "good", "bad", "blue", "red", "green", "yellow", "black",
    "white", "grey", "gray", "brown", "orange", "purple", "pink",
}

_CHUNK_SPLIT_RE = re.compile(
    r"[,.;:()\[\]/\\|]+|"
    r"\b(?:with|in|on|at|near|next to|beside|behind|in front of|above|below|"
    r"wearing|holding|standing|sitting|walking|looking at|showing|depicting)\b",
    re.IGNORECASE,
)


def _patch_florence2_compat() -> None:
    """Assure la compatibilité de Florence-2 (trust_remote_code) avec transformers récents."""
    from transformers.configuration_utils import PretrainedConfig
    from transformers.modeling_utils import PreTrainedModel
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    if not getattr(PretrainedConfig, "_florence_bos_patched", False):
        orig_cfg_getattribute = PretrainedConfig.__getattribute__

        def _safe_cfg_getattribute(self: Any, name: str) -> Any:
            if name == "forced_bos_token_id":
                try:
                    return orig_cfg_getattribute(self, name)
                except AttributeError:
                    return None
            return orig_cfg_getattribute(self, name)

        PretrainedConfig.__getattribute__ = _safe_cfg_getattribute  # type: ignore[method-assign]
        PretrainedConfig._florence_bos_patched = True  # type: ignore[attr-defined]

    if not getattr(PreTrainedTokenizerBase, "_florence_add_tokens_patched", False):
        orig_tok_getattribute = PreTrainedTokenizerBase.__getattribute__

        def _safe_tok_getattribute(self: Any, name: str) -> Any:
            if name == "additional_special_tokens":
                try:
                    return orig_tok_getattribute(self, name)
                except AttributeError:
                    extra = getattr(self, "extra_special_tokens", None)
                    if isinstance(extra, (list, tuple)):
                        return list(extra)
                    if isinstance(extra, dict):
                        return list(extra.values())
                    special_map = getattr(self, "special_tokens_map", None)
                    if isinstance(special_map, dict):
                        val = special_map.get("additional_special_tokens", [])
                        return list(val) if isinstance(val, (list, tuple)) else []
                    return []
            return orig_tok_getattribute(self, name)

        PreTrainedTokenizerBase.__getattribute__ = _safe_tok_getattribute  # type: ignore[method-assign]
        PreTrainedTokenizerBase._florence_add_tokens_patched = True  # type: ignore[attr-defined]

    if not getattr(PreTrainedModel, "_florence_sdpa_patched", False):
        if not hasattr(PreTrainedModel, "_supports_sdpa"):
            PreTrainedModel._supports_sdpa = True  # type: ignore[attr-defined]
        if not hasattr(PreTrainedModel, "_supports_flash_attn_2"):
            PreTrainedModel._supports_flash_attn_2 = False  # type: ignore[attr-defined]
        PreTrainedModel._florence_sdpa_patched = True  # type: ignore[attr-defined]


def _resolve_target_size(processor: Any, model: Any) -> int:
    img_proc = getattr(processor, "image_processor", None)
    size = getattr(img_proc, "size", None)
    if isinstance(size, dict):
        for k in ("height", "shortest_edge"):
            if isinstance(size.get(k), int) and size[k] > 0:
                return int(size[k])
    elif isinstance(size, int) and size > 0:
        return int(size)

    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
    img_size = getattr(vision_cfg, "image_size", None)
    if isinstance(img_size, int) and img_size > 0:
        return int(img_size)
    if isinstance(img_size, (list, tuple)) and len(img_size) > 0:
        return int(img_size[0])
    return 768


def load_florence2_model(
    model_id_or_path: str = DEFAULT_FLORENCE_MODEL,
    device: str = "cpu",
) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    _patch_florence2_compat()

    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    return model, processor, torch


def _extract_candidate_terms(caption: str) -> list[str]:
    cleaned = re.sub(r"<[^>]+>", " ", caption.lower())
    chunks = _CHUNK_SPLIT_RE.split(cleaned)
    terms: list[str] = []
    seen: set[str] = set()

    for chunk in chunks:
        words = [
            w
            for w in re.findall(r"[a-z0-9-]+", chunk)
            if w not in _STOP_WORDS_EN and not w.isdigit() and len(w) > 1
        ]
        if not words:
            continue

        if len(words) >= 2 and words[-1] not in _TRAILING_MODIFIERS_EN:
            if words[-2] in _TRAILING_MODIFIERS_EN or len(words) == 2:
                candidate = f"{words[-2]} {words[-1]}"
            else:
                candidate = words[-1]
        else:
            candidate = words[-1]

        if candidate in _STOP_WORDS_EN or candidate in _TRAILING_MODIFIERS_EN:
            continue
        if len(candidate) >= 2 and candidate not in seen:
            seen.add(candidate)
            terms.append(candidate)

    return terms[:12]


def predict_florence2_tags(
    image: Image.Image,
    model: Any,
    processor: Any,
    torch_mod: Any,
    device: str = "cpu",
    translate_fr: bool = True,
    prefix: str = "auto|",
    tag_map_fr: dict[str, str] | None = None,
    stop_tags: set[str] | None = None,
    todo_store: Any = None,
    translator_fn: Callable[[str], str] | None = None,
) -> list[str]:
    orig_w, orig_h = image.size
    rgb = image.convert("RGB")
    target_px = _resolve_target_size(processor, model)
    model_input_img = rgb.resize((target_px, target_px), Image.Resampling.BICUBIC)

    prompt = "<MORE_DETAILED_CAPTION>"
    inputs = processor(text=prompt, images=model_input_img, return_tensors="pt").to(device)
    if device == "cuda":
        inputs = {
            k: (v.half() if torch_mod.is_floating_point(v) else v)
            for k, v in inputs.items()
        }

    with torch_mod.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=160,
            num_beams=1,
            do_sample=False,
        )

    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text,
        task=prompt,
        image_size=(orig_w, orig_h),
    )
    caption = str(parsed.get(prompt, ""))
    raw_terms = _extract_candidate_terms(caption)

    stop_set = {s.strip().lower() for s in (stop_tags or set()) if s and s.strip()}
    fr_map = {
        k.strip().lower(): v.strip()
        for k, v in (tag_map_fr or {}).items()
        if k and k.strip() and v and v.strip()
    }
    untranslated: list[str] = []
    final_tags: list[str] = []

    for term in raw_terms:
        t_norm = term.strip().lower()
        if not t_norm or t_norm in stop_set:
            continue

        if translate_fr:
            if t_norm in fr_map:
                chosen = fr_map[t_norm]
            else:
                untranslated.append(t_norm)
                auto_tr = ""
                if translator_fn is not None:
                    try:
                        auto_tr = (translator_fn(t_norm) or "").strip()
                    except Exception:
                        auto_tr = ""
                chosen = auto_tr if auto_tr else t_norm
        else:
            chosen = t_norm

        chosen_clean = chosen.strip()
        if not chosen_clean:
            continue

        prefixed = (
            f"{prefix}{chosen_clean}"
            if prefix and not chosen_clean.startswith(prefix)
            else chosen_clean
        )
        if prefixed not in final_tags:
            final_tags.append(prefixed)

    if todo_store is not None and untranslated:
        todo_store.record_untranslated(untranslated)

    return final_tags
