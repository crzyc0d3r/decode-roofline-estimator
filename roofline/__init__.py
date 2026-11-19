"""Roofline estimates for LLM inference: when memory bandwidth, not compute, sets the token rate."""

from .attention import attention_traffic
from .hardware import GPU, GPUS, get_gpu
from .model import MODELS, ModelSpec, get_model
from .roofline import StepEstimate, break_even_batch, decode_step, fits_in_memory, prefill

__all__ = [
    "GPU",
    "GPUS",
    "MODELS",
    "ModelSpec",
    "StepEstimate",
    "attention_traffic",
    "break_even_batch",
    "decode_step",
    "fits_in_memory",
    "get_gpu",
    "get_model",
    "prefill",
]
