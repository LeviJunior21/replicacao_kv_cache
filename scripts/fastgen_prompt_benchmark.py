#!/usr/bin/env python3
"""Compare full KV cache against FastGen-style hybrid cache on one prompt."""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from cache import add_cache_arguments, cache_compatibility
from generation_utils import (
    add_generation_arguments,
    compile_funcs,
    compute_max_seq_length,
    device_sync,
    generate,
    get_model_size,
    load_model,
    merge_cache_config,
    reset_caches,
    setup_caches,
)
from tokenizer import encode, get_tokenizer
from tp import maybe_init_dist


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _cache_args(
    cache_config: str, checkpoint_path: Path, device: str
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cache_config", type=str, default=cache_config)
    add_generation_arguments(parser)
    add_cache_arguments(parser)
    args = parser.parse_args(
        [
            "--cache_config",
            cache_config,
            "--checkpoint_path",
            str(checkpoint_path),
            "--device",
            device,
        ]
    )
    args = merge_cache_config(args)
    args.compile = False
    cache_compatibility(args)
    return args


def _load_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return args.prompt_file.read_text(encoding="utf-8").strip()
    return args.prompt


def _run_once(
    *,
    cache_name: str,
    cache_args: argparse.Namespace,
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    prefill,
    decode_one_token,
    terminator_ids: list[int],
    is_chat: bool,
    device: str,
    attn_top_k: float,
    feed_long_prompts: bool,
) -> dict[str, Any]:
    if "cuda" in device:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    input_ids = encode(tokenizer, prompt, device=device, is_chat=is_chat)
    _, max_seq_length = compute_max_seq_length(model, [input_ids], None, max_new_tokens)

    runtime_cache_args = deepcopy(vars(cache_args))
    setup_caches(model, tokenizer, input_ids.device, max_seq_length, runtime_cache_args)

    device_sync(device=device)
    started = time.perf_counter()
    y, _, perf_stats = generate(
        model,
        input_ids,
        prefill,
        decode_one_token,
        max_new_tokens=max_new_tokens,
        terminator_ids=terminator_ids,
        attn_top_k=attn_top_k,
        feed_long_prompts=feed_long_prompts,
    )
    wall_seconds = time.perf_counter() - started
    device_sync(device=device)

    output = tokenizer.decode(y.tolist())
    generated_text = tokenizer.decode(y[input_ids.size(0) :].tolist())
    cache_stats = model.get_cache_stats(input_ids.size(0), perf_stats["decode_tokens"])
    reset_caches(model)

    return {
        "cache_config": cache_name,
        "prompt_tokens": input_ids.size(0),
        "max_seq_length": max_seq_length,
        "generation": generated_text,
        "full_text": output,
        "perf": perf_stats,
        "wall_seconds": wall_seconds,
        "cache_stats": cache_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a single-prompt FastGen reproduction benchmark."
    )
    parser.add_argument(
        "--prompt",
        default="Explique em portugues, em poucas linhas, por que comprimir o KV cache pode acelerar LLMs.",
        help="Prompt text. Ignored when --prompt_file is provided.",
    )
    parser.add_argument("--prompt_file", type=Path, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--cache_configs",
        nargs="+",
        default=["full", "fastgen"],
        help="Cache config names from ./cache_configs, e.g. full fastgen hybrid.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=Path,
        default=ROOT / "checkpoints/Qwen/Qwen2-0.5B-Instruct/model.pth",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device passed to torch.",
    )
    parser.add_argument("--attn_top_k", type=float, default=1.0)
    parser.add_argument("--feed_long_prompts", action="store_true")
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=ROOT / "results/fastgen_prompt_benchmark",
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    assert args.checkpoint_path.is_file(), (
        f"Checkpoint nao encontrado: {args.checkpoint_path}. "
        "Rode scripts/reproduce_fastgen.sh para baixar/converter um modelo."
    )

    if "fastgen" in args.cache_configs and args.device.startswith("cuda"):
        print("Note: FastGen/hybrid neste repo nao usa --compile.")

    prompt = _load_prompt(args)
    tokenizer_path = args.checkpoint_path.parent / "tokenizer.model"
    if not tokenizer_path.is_file():
        tokenizer_path = args.checkpoint_path.parent

    rank = maybe_init_dist()
    use_tp = rank is not None
    precision = torch.bfloat16
    is_chat = (
        "chat" in str(args.checkpoint_path).lower()
        or "instruct" in str(args.checkpoint_path).lower()
    )

    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print("Loading model ...")
    load_started = time.perf_counter()
    model = load_model(args.checkpoint_path, args.device, precision, use_tp)
    device_sync(device=args.device)
    load_seconds = time.perf_counter() - load_started
    print(f"Model loaded in {load_seconds:.2f}s")

    tokenizer = get_tokenizer(tokenizer_path, args.checkpoint_path, is_chat=is_chat)
    terminator_ids = tokenizer.get_terminator_ids()
    model_size_gb = get_model_size(model) / 1e9
    prefill, decode_one_token = compile_funcs(False)

    torch.manual_seed(args.seed)
    results = []
    for cache_name in args.cache_configs:
        print(f"\n=== {cache_name} ===")
        cache_args = _cache_args(cache_name, args.checkpoint_path, args.device)
        result = _run_once(
            cache_name=cache_name,
            cache_args=cache_args,
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            prefill=prefill,
            decode_one_token=decode_one_token,
            terminator_ids=terminator_ids,
            is_chat=is_chat,
            device=args.device,
            attn_top_k=args.attn_top_k,
            feed_long_prompts=args.feed_long_prompts,
        )
        perf = result["perf"]
        stats = result["cache_stats"]
        print(result["generation"].strip())
        print(
            "speed: "
            f"{perf['total_toks_per_sec']:.2f} tok/s total, "
            f"{perf['decode_toks_per_sec']:.2f} tok/s decode; "
            f"time={perf['total_seconds']:.2f}s; "
            f"cache_mem={stats['cache_memory_gb']:.4f} GB; "
            f"compression={stats.get('compression_ratio_avg', 0):.2%}"
        )
        results.append(result)

    baseline = next((r for r in results if r["cache_config"] == "full"), None)
    summary = []
    for result in results:
        perf = result["perf"]
        stats = result["cache_stats"]
        row = {
            "cache_config": result["cache_config"],
            "prompt_tokens": result["prompt_tokens"],
            "decode_tokens": perf["decode_tokens"],
            "total_seconds": perf["total_seconds"],
            "decode_toks_per_sec": perf["decode_toks_per_sec"],
            "total_toks_per_sec": perf["total_toks_per_sec"],
            "cache_memory_gb": stats["cache_memory_gb"],
            "compression_ratio_avg": stats.get("compression_ratio_avg", 0),
        }
        if baseline is not None:
            row["speedup_vs_full_seconds"] = (
                baseline["perf"]["total_seconds"] / perf["total_seconds"]
            )
            row["cache_memory_vs_full"] = (
                stats["cache_memory_gb"] / baseline["cache_stats"]["cache_memory_gb"]
                if baseline["cache_stats"]["cache_memory_gb"]
                else None
            )
        summary.append(row)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_path": args.checkpoint_path,
        "model_size_gb": model_size_gb,
        "load_seconds": load_seconds,
        "prompt": prompt,
        "summary": summary,
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")

    print("\n=== summary ===")
    for row in summary:
        speedup = row.get("speedup_vs_full_seconds")
        speedup_text = "" if speedup is None else f", speedup_vs_full={speedup:.2f}x"
        print(
            f"{row['cache_config']}: {row['total_seconds']:.2f}s, "
            f"{row['total_toks_per_sec']:.2f} tok/s, "
            f"cache={row['cache_memory_gb']:.4f} GB, "
            f"compression={row['compression_ratio_avg']:.2%}{speedup_text}"
        )
    print(f"\nSaved JSON: {out_file}")


if __name__ == "__main__":
    main()
