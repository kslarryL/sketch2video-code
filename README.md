# Sketch + Prompt → Video (Code Framework)

This repository is a **code-based reimplementation scaffold** of a ComfyUI workflow (Wan VACE sketch-to-video pipeline). The goal is to replace node-based ComfyUI execution with a **reproducible, modular Python framework** suitable for research experiments and paper-ready evaluation.

## What’s inside (initial scaffold)
- `comfy_workflows/`: the original ComfyUI workflow JSON (for traceability)
- `scripts/extract_workflow_params.py`: extracts key parameters (models, sampler, prompts, sizes, etc.) from the workflow JSON
- `src/`: placeholder modules for future code-based pipeline implementation

## Quick start

### 1) Create and activate a conda environment
```bash
conda create -n sketch2video python=3.10 -y
conda activate sketch2video
pip install -r requirements.txt
```

### 2) Extract parameters from the ComfyUI workflow
```bash
python scripts/extract_workflow_params.py \
  --workflow comfy_workflows/From_sketch_to_video_workflow.json \
  --out outputs/workflow_params.json
```

This will print a readable summary to the terminal and save a structured JSON file under `outputs/`.

## Repository structure
```
sketch2video-code/
├─ comfy_workflows/
├─ scripts/
├─ data
├─ configs
|  ├─ inputs/
├─ src/
│  ├─ configs/
│  ├─ conditioning/
│  ├─ io/
│  ├─ models/
│  └─ pipeline/
├─ outputs/               # ignored by git
├─ requirements.txt
└─ README.md
```

## Notes
- Do **NOT** commit large model weights (`.safetensors`, `.ckpt`, etc.). See `.gitignore`.
- Keep all experiments reproducible: seeds, prompts, steps, cfg, denoise, resolution, frame length.
