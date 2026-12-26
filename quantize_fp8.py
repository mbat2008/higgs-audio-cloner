#!/usr/bin/env python3
"""Pre-quantize local bosonai/higgs-audio-v3-tts-4b weights to serialized FP8
so SGLang-Omni allocates 1-byte FP8 weights directly on 8 GB+ GPUs (zero CPU offload).
"""

import json
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_REPO = os.environ.get("HIGGS_SOURCE_REPO", "bosonai/higgs-audio-v3-tts-4b")
DST_DIR = Path(os.environ.get("HIGGS_FP8_DIR", str(Path.home() / "higgs-audio-v3-tts-4b-fp8")))

LINEAR_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0


def should_quantize(key: str) -> bool:
    return key.startswith("body.layers.") and key.endswith(LINEAR_SUFFIXES)


def resolve_source_dir() -> Path:
    custom = os.environ.get("HIGGS_SOURCE_DIR")
    if custom and Path(custom).exists():
        return Path(custom)
    try:
        return Path(snapshot_download(MODEL_REPO, local_files_only=True))
    except Exception:
        print(f"Downloading {MODEL_REPO} from Hugging Face...")
        return Path(snapshot_download(MODEL_REPO))


def main():
    t0 = time.time()
    src_dir = resolve_source_dir()
    DST_DIR.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files (tokenizer, templates, assets, etc.)
    for item in src_dir.iterdir():
        if item.name in ("model.safetensors", "model.safetensors.index.json", "config.json"):
            continue
        dst_item = DST_DIR / item.name
        if item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    # Write updated config.json with serialized FP8 quantization_config
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    quant_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
    }
    cfg["quantization_config"] = quant_cfg
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["quantization_config"] = quant_cfg
    (DST_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Quantize linear weights to float8_e4m3fn + per-tensor float32 weight_scale
    src_weights = src_dir / "model.safetensors"
    out_tensors: dict[str, torch.Tensor] = {}
    quantized_count = 0
    saved_bytes = 0

    print(f"Quantizing {src_weights} -> {DST_DIR / 'model.safetensors'} ...")
    with safe_open(str(src_weights), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if should_quantize(key):
                w_f32 = tensor.float()
                amax = w_f32.abs().max()
                scale = (amax / FP8_MAX).clamp(min=1e-12).to(torch.float32)
                qweight = (w_f32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                out_tensors[key] = qweight.contiguous()
                scale_key = key[: -len(".weight")] + ".weight_scale"
                out_tensors[scale_key] = scale.reshape(1).contiguous()
                quantized_count += 1
                saved_bytes += tensor.nbytes - qweight.nbytes
            else:
                out_tensors[key] = tensor.contiguous()

    save_file(out_tensors, str(DST_DIR / "model.safetensors"))
    elapsed = time.time() - t0
    new_size_gb = (DST_DIR / "model.safetensors").stat().st_size / (1024**3)
    print(
        f"Done in {elapsed:.1f}s! Quantized {quantized_count} linear layers "
        f"(saved {saved_bytes / (1024**3):.2f} GiB). New safetensors size: {new_size_gb:.2f} GiB"
    )


if __name__ == "__main__":
    main()
