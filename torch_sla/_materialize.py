"""Materialisation helpers for tensors leaving PyTorch (NumPy, C/CUDA APIs, I/O).

PyTorch represents ``.conj()`` and lazy negation (e.g. ``torch._neg_view``,
``.mH``) as view bits without copying storage. Any code that hands raw storage
to NumPy (``.numpy()``), ``safetensors``, or a C/CUDA extension via
``.data_ptr()`` must resolve those bits first; otherwise PyTorch raises
``RuntimeError`` or the foreign library silently reads unconjugated/unnegated
bytes.

Every external boundary in ``torch_sla`` routes through :func:`materialize_tensor`
or :func:`to_numpy` so lazy conjugate and negative views work uniformly.
"""
from __future__ import annotations

import numpy as np
import torch


def materialize_tensor(t: torch.Tensor, *, contiguous: bool = False) -> torch.Tensor:
    """Resolve PyTorch's lazy conjugate and negative view bits.

    For regular tensors without those bits set, ``resolve_conj()`` and
    ``resolve_neg()`` are zero-cost no-ops returning the same tensor.
    """
    out = t.resolve_conj().resolve_neg()
    if contiguous:
        out = out.contiguous()
    return out


def to_numpy(t: torch.Tensor, *, copy: bool = False) -> np.ndarray:
    """Convert a PyTorch tensor to a NumPy array safely.

    Detaches from autograd, resolves lazy conjugate and negative view bits,
    moves to CPU (optionally copying so host buffers are not aliased), and
    returns ``.numpy()``.
    """
    t_mat = materialize_tensor(t.detach())
    if copy:
        return t_mat.to("cpu", copy=True).numpy()
    return t_mat.cpu().numpy()
