"""
handle_cpu_gpu.py
CPU/GPU selection for the translation model and YOLO, including Hugging Face ZeroGPU support.
Origin: slt-demo only.

IMPORTANT: import this module before anything that imports torch (backend.py imports it first),
because the ZeroGPU `spaces` package has to be imported before torch.
"""

import os

# ==============================================================================
# 1. HUGGING FACE ZEROGPU
# ==============================================================================

# Hugging Face ZeroGPU: `spaces` has to be imported before torch. Outside a ZeroGPU Space it isn't
# installed, so @spaces.GPU becomes a no-op and the model simply runs on the device chosen below.
try:
    import spaces
except ImportError:
    class spaces:
        @staticmethod
        def GPU(fn=None, duration=None):
            return fn if fn else (lambda f: f)

import torch


# ==============================================================================
# 2. DEVICE AND PRECISION
# ==============================================================================

def select_device():
    """
    Device and precision for the translation model, from environment variables:
      SLT_DEVICE = auto (default: GPU if available) | cuda | cpu
      SLT_DTYPE  = auto (default: BF16 on GPU as in training, FP32 on CPU) | bf16 | float32
    """
    device_choice = os.environ.get("SLT_DEVICE", "auto").lower()
    dtype_choice = os.environ.get("SLT_DTYPE", "auto").lower()
    if device_choice not in ("auto", "cuda", "cpu"):
        raise ValueError(f"SLT_DEVICE must be auto, cuda or cpu, not {device_choice!r}")
    if dtype_choice not in ("auto", "bf16", "float32"):
        raise ValueError(f"SLT_DTYPE must be auto, bf16 or float32, not {dtype_choice!r}")
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SLT_DEVICE=cuda, but no GPU is available. Use SLT_DEVICE=cpu or auto.")

    use_cuda = device_choice == "cuda" or (device_choice == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = dtype_choice == "bf16" or (dtype_choice == "auto" and device.type == "cuda")
    return device, torch.bfloat16 if use_bf16 else torch.float32


DEVICE, DTYPE = select_device()
# YOLO runs outside the @spaces.GPU call, and on ZeroGPU CUDA is only usable inside it
POSE_DEVICE = "cpu" if os.environ.get("SPACES_ZERO_GPU") else DEVICE.type
