#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract key parameters from a ComfyUI workflow JSON (nodes/links format).
Works with:
- workflow["nodes"] as a list of dict nodes (common)
- workflow["nodes"] as a dict keyed by id (less common)
- Some exports that wrap nodes under "prompt" (best-effort)

Outputs a compact summary JSON for reproducible code migration.
Only uses Python stdlib.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def is_dict(x: Any) -> bool:
    return isinstance(x, dict)


def is_list(x: Any) -> bool:
    return isinstance(x, list)


def safe_dict_get(d: Any, key: str, default: Any = None) -> Any:
    if isinstance(d, dict):
        return d.get(key, default)
    return default


def normalize_nodes(workflow: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Return mapping: node_id(str) -> node(dict)
    Supports multiple ComfyUI export formats.
    """
    # Most common: {"nodes": [ {...}, {...} ], "links": [...]}
    nodes_obj = safe_dict_get(workflow, "nodes", None)

    # Some exports store "prompt": {"1": {...}, "2": {...}} (API prompt format)
    # We'll try to treat these as nodes as well (best-effort).
    prompt_obj = safe_dict_get(workflow, "prompt", None)

    out: Dict[str, Dict[str, Any]] = {}

    if is_list(nodes_obj):
        for n in nodes_obj:
            if not is_dict(n):
                continue
            nid = safe_dict_get(n, "id", None)
            if nid is None:
                # Sometimes id could be under "node_id"
                nid = safe_dict_get(n, "node_id", None)
            if nid is None:
                continue
            out[str(nid)] = n
        return out

    if is_dict(nodes_obj):
        # Already keyed by id
        for k, v in nodes_obj.items():
            if is_dict(v):
                out[str(k)] = v
        if out:
            return out

    if is_dict(prompt_obj):
        # Prompt format nodes: each node has "class_type" and "inputs"
        for k, v in prompt_obj.items():
            if not is_dict(v):
                continue
            # Convert to a pseudo "nodes" format to reuse parsing logic
            pseudo = {
                "id": k,
                "type": safe_dict_get(v, "class_type", None),
                "inputs": safe_dict_get(v, "inputs", {}),
                # widgets_values not available in prompt format
            }
            out[str(k)] = pseudo
        return out

    return out


def normalize_links(workflow: Dict[str, Any]) -> List[Any]:
    links = safe_dict_get(workflow, "links", [])
    return links if is_list(links) else []


def extract_text_prompts(nodes: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Extract positive/negative prompts from CLIPTextEncode-like nodes.
    Handles various node types by matching substring.
    """
    positives: List[str] = []
    negatives: List[str] = []

    for nid, n in nodes.items():
        ntype = safe_dict_get(n, "type", "") or ""
        inputs = safe_dict_get(n, "inputs", {}) or {}
        widgets = safe_dict_get(n, "widgets_values", None)

        # Common ComfyUI node types:
        # - "CLIPTextEncode" for SD
        # - Some custom nodes may include "Text Encode" in type
        if "TextEncode" in ntype or "Text Encode" in ntype or "CLIPTextEncode" in ntype:
            # Preferred: inputs["text"]
            text = safe_dict_get(inputs, "text", None)
            if text is None and is_list(widgets) and len(widgets) > 0:
                # Sometimes text is the first widget
                text = widgets[0]
            if isinstance(text, str) and text.strip():
                # Decide pos/neg heuristically by node title/type/name
                # Many workflows name nodes; try several fields
                title = safe_dict_get(n, "title", "") or safe_dict_get(n, "name", "") or ""
                mark = (ntype + " " + title).lower()
                if "neg" in mark or "negative" in mark:
                    negatives.append(text.strip())
                else:
                    positives.append(text.strip())

    # Fallback: if we found two texts but none marked negative, keep first as pos, second as neg
    if positives and not negatives and len(positives) >= 2:
        # Very conservative: don't delete; just also assign the last as negative candidate
        negatives.append(positives[-1])

    return {"positive": positives, "negative": negatives}


def extract_model_loaders(nodes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract model/vae/clip and lora names from loader nodes.
    Works best for nodes that store model names in widgets_values.
    """
    models = {
        "unet_or_model": [],
        "vae": [],
        "clip_or_text_encoder": [],
        "lora": [],
    }

    for nid, n in nodes.items():
        ntype = safe_dict_get(n, "type", "") or ""
        widgets = safe_dict_get(n, "widgets_values", None)
        inputs = safe_dict_get(n, "inputs", {}) or {}

        def push(bucket: str, val: Any):
            if isinstance(val, str) and val.strip():
                models[bucket].append(val.strip())

        # UNET / Model loader (custom names vary)
        if "UNETLoader" in ntype or ("ModelLoader" in ntype and "LoRA" not in ntype):
            if is_list(widgets) and len(widgets) > 0:
                push("unet_or_model", widgets[0])
            else:
                push("unet_or_model", safe_dict_get(inputs, "model_name", None))

        # VAE loader
        if "VAELoader" in ntype or ("VAE" in ntype and "Loader" in ntype):
            if is_list(widgets) and len(widgets) > 0:
                push("vae", widgets[0])
            else:
                push("vae", safe_dict_get(inputs, "vae_name", None))

        # CLIP / text encoder loader
        if "CLIPLoader" in ntype or "TextEncoder" in ntype or "T5" in ntype:
            if is_list(widgets) and len(widgets) > 0:
                push("clip_or_text_encoder", widgets[0])
            else:
                push("clip_or_text_encoder", safe_dict_get(inputs, "clip_name", None))

        # LoRA loader
        if "LoraLoader" in ntype or "LoRALoader" in ntype or "Lora" in ntype and "Loader" in ntype:
            # Typical widgets: [lora_name, strength_model, strength_clip]
            if is_list(widgets) and len(widgets) > 0:
                lora_name = widgets[0]
                strength_model = widgets[1] if len(widgets) > 1 else None
                strength_clip = widgets[2] if len(widgets) > 2 else None
                if isinstance(lora_name, str) and lora_name.strip():
                    models["lora"].append({
                        "name": lora_name.strip(),
                        "strength_model": strength_model,
                        "strength_clip": strength_clip,
                    })
            else:
                # Some nodes store in inputs
                lora_name = safe_dict_get(inputs, "lora_name", None)
                if isinstance(lora_name, str) and lora_name.strip():
                    models["lora"].append({
                        "name": lora_name.strip(),
                        "strength_model": safe_dict_get(inputs, "strength_model", None),
                        "strength_clip": safe_dict_get(inputs, "strength_clip", None),
                    })

    # Deduplicate simple lists
    for k in ["unet_or_model", "vae", "clip_or_text_encoder"]:
        dedup = []
        seen = set()
        for item in models[k]:
            if item not in seen:
                dedup.append(item)
                seen.add(item)
        models[k] = dedup

    return models


def extract_sampler_and_video(nodes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract KSampler-style parameters and WanVaceToVideo parameters.
    """
    sampler: Dict[str, Any] = {}
    video: Dict[str, Any] = {}

    for nid, n in nodes.items():
        ntype = safe_dict_get(n, "type", "") or ""
        widgets = safe_dict_get(n, "widgets_values", None)
        inputs = safe_dict_get(n, "inputs", {}) or {}

        # KSampler common widgets order in ComfyUI:
        # [steps, cfg, sampler_name, scheduler_name, denoise, seed] (varies by custom node)
        if ntype == "KSampler" or "KSampler" in ntype:
            if is_list(widgets):
                sampler = {
                    "steps": widgets[0] if len(widgets) > 0 else None,
                    "cfg": widgets[1] if len(widgets) > 1 else None,
                    "sampler": widgets[2] if len(widgets) > 2 else None,
                    "scheduler": widgets[3] if len(widgets) > 3 else None,
                    "denoise": widgets[4] if len(widgets) > 4 else None,
                    "seed": widgets[5] if len(widgets) > 5 else None,
                }
            else:
                # Prompt format fallback
                sampler = {
                    "steps": safe_dict_get(inputs, "steps", None),
                    "cfg": safe_dict_get(inputs, "cfg", None),
                    "sampler": safe_dict_get(inputs, "sampler_name", None),
                    "scheduler": safe_dict_get(inputs, "scheduler", None),
                    "denoise": safe_dict_get(inputs, "denoise", None),
                    "seed": safe_dict_get(inputs, "seed", None),
                }

        # Wan VACE to video node (your workflow uses this)
        if "WanVaceToVideo" in ntype or "VaceToVideo" in ntype or "VACE" in ntype:
            if is_list(widgets):
                # Your workflow: widgets_values: [width, height, length, batch_size? ...] (varies)
                video = {
                    "width": widgets[0] if len(widgets) > 0 else None,
                    "height": widgets[1] if len(widgets) > 1 else None,
                    "length": widgets[2] if len(widgets) > 2 else None,
                }
                # Store extras if present
                if len(widgets) > 3:
                    video["extra_widgets"] = widgets[3:]
            else:
                video = {
                    "width": safe_dict_get(inputs, "width", None),
                    "height": safe_dict_get(inputs, "height", None),
                    "length": safe_dict_get(inputs, "length", None),
                }

    return {"sampler": sampler, "video": video}


def collect(workflow: Dict[str, Any]) -> Dict[str, Any]:
    nodes = normalize_nodes(workflow)
    links = normalize_links(workflow)

    prompts = extract_text_prompts(nodes)
    loaders = extract_model_loaders(nodes)
    sv = extract_sampler_and_video(nodes)

    summary: Dict[str, Any] = {
        "format": "comfyui_workflow_summary_v1",
        "node_count": len(nodes),
        "link_count": len(links),
        "models": loaders,
        "prompts": prompts,
        "sampler": sv.get("sampler", {}),
        "video": sv.get("video", {}),
        "notes": [
            "This is a best-effort extractor for code migration baseline.",
            "Some parameters may not be present if the workflow JSON uses prompt-format or custom nodes.",
        ],
    }

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow", required=True, help="Path to ComfyUI workflow JSON")
    ap.add_argument("--out", required=True, help="Path to output summary JSON")
    args = ap.parse_args()

    wf = load_json(args.workflow)
    if not isinstance(wf, dict):
        raise ValueError("Workflow JSON root must be a dict/object.")

    summary = collect(wf)

    ensure_dir(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Print a compact console summary
    print("=== Extracted Workflow Summary ===")
    print(f"Nodes: {summary['node_count']}, Links: {summary['link_count']}")
    print("Models:")
    print("  UNet/Model:", summary["models"]["unet_or_model"])
    print("  VAE:", summary["models"]["vae"])
    print("  CLIP/TextEnc:", summary["models"]["clip_or_text_encoder"])
    print("  LoRA:", [x.get("name") for x in summary["models"]["lora"] if isinstance(x, dict)])
    print("Sampler:", summary.get("sampler", {}))
    print("Video:", summary.get("video", {}))
    pos = summary["prompts"].get("positive", [])
    neg = summary["prompts"].get("negative", [])
    print("Prompts:")
    print("  Positive:", (pos[0][:120] + "...") if pos else "(none)")
    print("  Negative:", (neg[0][:120] + "...") if neg else "(none)")
    print("Saved to:", args.out)


if __name__ == "__main__":
    main()
