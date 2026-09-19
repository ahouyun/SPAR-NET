"""Model complexity and inference-speed measurement."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor, nn


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def state_size_mb(model: nn.Module) -> float:
    total_bytes = 0
    for tensor in model.state_dict().values():
        total_bytes += tensor.numel() * tensor.element_size()
    return total_bytes / (1024.0 * 1024.0)


def gflops(model: nn.Module, example: Tensor) -> float | None:
    try:
        from thop import profile  # type: ignore
    except ImportError:
        return None
    try:
        with torch.no_grad():
            macs, _ = profile(model, inputs=(example,), verbose=False)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return float(macs * 2.0 / 1e9)


@torch.no_grad()
def inference_fps(
    model: nn.Module, example: Tensor, warmup: int = 20, iterations: int = 100
) -> float:
    model.eval()
    for _ in range(max(0, warmup)):
        model(example)
    if example.is_cuda:
        torch.cuda.synchronize(example.device)
    start = time.perf_counter()
    for _ in range(iterations):
        model(example)
    if example.is_cuda:
        torch.cuda.synchronize(example.device)
    elapsed = time.perf_counter() - start
    return float(iterations / max(elapsed, 1e-12))


def measure_model(
    model: nn.Module,
    example: Tensor,
    name: str = "model",
    warmup: int = 20,
    iterations: int = 100,
) -> dict[str, Any]:
    model = model.to(example.device)
    return {
        "Model": name,
        "Parameters (M)": parameter_count(model) / 1e6,
        "Model Size (MB)": state_size_mb(model),
        "GFLOPs": gflops(model, example),
        "Inference FPS": inference_fps(
            model, example, warmup=warmup, iterations=iterations
        ),
    }
