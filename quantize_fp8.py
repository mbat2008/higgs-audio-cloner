#!/usr/bin/env python3
"""CPU-safe BF16 -> FP8 quantizer for mbat2008/chiaki-higgs-v3-native.

Converts transformer backbone linear layers to serialized float8_e4m3fn with
per-tensor float32 weight_scale while keeping audio codec weights, embeddings,
norms, and output heads in BF16 so SGLang-Omni fits comfortably in 8 GB VRAM.
Supports both single-file and sharded safetensors checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

STUDIO_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = os.environ.get("HIGGS_SOURCE_REPO", "mbat2008/chiaki-higgs-v3-native")
DEFAULT_SRC_DIR = Path(
    os.environ.get("HIGGS_SOURCE_DIR", str(STUDIO_DIR / "models" / "chiaki-higgs-v3-native"))
)
DEFAULT_DST_DIR = Path(
    os.environ.get("HIGGS_FP8_DIR", str(STUDIO_DIR / "models" / "chiaki-higgs-v3-tts-4b-fp8"))
)

LINEAR_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

LAYER_PREFIXES = ("body.layers.", "model.layers.", "language_model.model.layers.")

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0


def should_quantize(key: str, tensor: torch.Tensor) -> bool:
    """Quantize 2D transformer backbone linear weights only; keep codec/embeddings in BF16."""
    if tensor.ndim != 2:
        return False
    if any(skip in key for skip in ("codec", "audio", "embed", "norm", "lm_head", "vocoder")):
        return False
    return key.startswith(LAYER_PREFIXES) and key.endswith(LINEAR_SUFFIXES)


def find_safetensor_files(src_dir: Path) -> list[Path]:
    single = src_dir / "model.safetensors"
    if single.exists():
        return [single]
    index_file = src_dir / "model.safetensors.index.json"
    if index_file.exists():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx.get("weight_map", {}).values()))
        shards = [src_dir / name for name in shard_names if (src_dir / name).exists()]
        if shards:
            return shards
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors weight files found in {src_dir}")
    return shards


def resolve_source_dir(src_dir: Path, repo_id: str) -> Path:
    if src_dir.exists() and (src_dir / "config.json").exists():
        try:
            find_safetensor_files(src_dir)
            return src_dir
        except FileNotFoundError:
            pass

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    print(f"Downloading {repo_id} -> {src_dir} ...")
    src_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(src_dir),
        token=token,
    )
    return src_dir


def main():
    parser = argparse.ArgumentParser(description="Quantize BF16 Higgs Audio v3 checkpoint to FP8 on CPU.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repo ID")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC_DIR, help="Local BF16 source directory")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST_DIR, help="Output FP8 directory")
    args = parser.parse_args()

    t0 = time.time()
    src_dir = resolve_source_dir(args.src, args.repo)
    dst_dir = args.dst
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files (tokenizer, templates, assets, etc.)
    for item in src_dir.iterdir():
        if (
            item.name == "config.json"
            or item.name == "model.safetensors.index.json"
            or item.suffix == ".safetensors"
            or item.name.startswith(".cache")
        ):
            continue
        dst_item = dst_dir / item.name
        if item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    # Write updated config.json with serialized FP8 quantization_config (no sampling fields)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    quant_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
    }
    cfg["quantization_config"] = quant_cfg
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["quantization_config"] = quant_cfg
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Ensure generation_config.json exists with conservative sampling defaults
    gen_cfg_dst = dst_dir / "generation_config.json"
    if not gen_cfg_dst.exists():
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        eos_id = text_cfg.get("eos_token_id", 151643)
        bos_id = text_cfg.get("bos_token_id", 151643)
        gen_cfg = {
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "pad_token_id": eos_id,
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.85,
            "top_k": 50,
            "repetition_penalty": 1.12,
        }
        gen_cfg_dst.write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")

    # Quantize linear weights to float8_e4m3fn + per-tensor float32 weight_scale on CPU
    src_files = find_safetensor_files(src_dir)
    out_tensors: dict[str, torch.Tensor] = {}
    quantized_count = 0
    kept_bf16_count = 0
    saved_bytes = 0

    print(f"Quantizing {len(src_files)} safetensors file(s) from {src_dir} -> {dst_dir / 'model.safetensors'} ...")
    for sf_path in src_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if should_quantize(key, tensor):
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
                    kept_bf16_count += 1

    if quantized_count == 0:
        raise RuntimeError(
            "No backbone linear layers matched quantization patterns! "
            f"Sample keys: {list(out_tensors.keys())[:10]}"
        )

    out_path = dst_dir / "model.safetensors"
    save_file(out_tensors, str(out_path))
    elapsed = time.time() - t0
    new_size_gb = out_path.stat().st_size / (1024**3)
    print(
        f"Done in {elapsed:.1f}s! Quantized {quantized_count} linear layers "
        f"(kept {kept_bf16_count} codec/embedding/norm tensors in original precision; "
        f"saved {saved_bytes / (1024**3):.2f} GiB). New safetensors size: {new_size_gb:.2f} GiB"
    )


if __name__ == "__main__":
    main()
