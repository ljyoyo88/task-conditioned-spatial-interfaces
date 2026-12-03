"""Torch 2.2.1-compatible runtime setup, shared by training and inference."""
import os

import torch


def configure_runtime(device="cpu", threads=None):
    # Must precede CUDA probing/model allocation and hence the first cuBLAS call.
    workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.startswith("cuda"):
        if workspace not in (":4096:8", ":16:8"):
            raise RuntimeError("Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                               "or :16:8; set it before starting Python")
        if not torch.cuda.is_available():
            raise RuntimeError("cuda:0 requested but CUDA is unavailable; use --device cpu")
    if threads is not None:
        torch.set_num_threads(threads)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    mha = getattr(torch.backends, "mha", None)
    controlled = hasattr(mha, "set_fastpath_enabled")
    if controlled:
        mha.set_fastpath_enabled(False)
    # 2.2.1 has no public MHA fastpath switch. Training with gradients uses the
    # ordinary path; eval with no_grad/inference_mode can use native fastpaths.
    cuda = getattr(torch.backends, "cuda", None)
    matmul = getattr(cuda, "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)
    for backend, name in ((matmul, "allow_tf32"), (cudnn, "allow_tf32"), (cudnn, "benchmark")):
        if hasattr(backend, name):
            setattr(backend, name, False)
    # Use math SDPA rather than relying on a fused backward kernel's
    # version-dependent determinism guarantees.
    sdp = {}
    for name, enabled in (("enable_flash_sdp", False), ("enable_mem_efficient_sdp", False),
                          ("enable_math_sdp", True)):
        if hasattr(cuda, name):
            getattr(cuda, name)(enabled)
            sdp[name] = enabled
    return {"cublas_workspace_config": workspace,
            "mha_fastpath_control": "disabled" if controlled else "unavailable; native eval fastpath may run",
            "sdp_backends": sdp}
