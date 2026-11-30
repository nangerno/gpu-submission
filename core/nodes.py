"""Node entries for Inkling 2 Mini on a TP2/EP2 H200 lane: attention blocks and MoE blocks.

Each entry runs stock's own ``module.forward`` inside the routes of the enabled levers. A lever is a module in
``core/levers`` exposing ``prepare(module)`` (once per bound module; raise if the module is not the shape it was
measured on) and ``routed(module, args, kwargs)`` (a context manager that swaps one stock function for this call
only, by literal attribute assignment; see ``levers/template.py``). With no lever enabled every call is stock's,
so this file alone must audit bit-equal.

SGLang is imported inside the functions: the bundle is imported by ``cacheon verify`` outside the arena image.
"""

from __future__ import annotations

import contextlib

ATTN_LEVERS: tuple = ()
MOE_LEVERS: tuple = ()


def prepare_attn(module):
    from sglang.srt.models.inkling_common.inkling2_attn import Inkling2Attention

    if not isinstance(module, Inkling2Attention):
        raise TypeError(f"this node serves Inkling2Attention, got {type(module).__name__}")
    for lever in ATTN_LEVERS:
        lever.prepare(module)
    return module


def forward_attn(module, *args, **kwargs):
    with contextlib.ExitStack() as routes:
        for lever in ATTN_LEVERS:
            routes.enter_context(lever.routed(module, args, kwargs))
        return module.forward(*args, **kwargs)


def prepare_moe(module):
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2MoE

    if not isinstance(module, Inkling2MoE):
        raise TypeError(f"this node serves Inkling2MoE, got {type(module).__name__}")
    for lever in MOE_LEVERS:
        lever.prepare(module)
    return module


def forward_moe(module, *args, **kwargs):
    with contextlib.ExitStack() as routes:
        for lever in MOE_LEVERS:
            routes.enter_context(lever.routed(module, args, kwargs))
        return module.forward(*args, **kwargs)
