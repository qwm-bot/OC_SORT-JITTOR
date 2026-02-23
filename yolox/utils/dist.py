#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Lightweight distributed helpers for Jittor.
This repo defaults to single-process execution.
"""

import functools
import logging
import pickle
import time

import numpy as np
import jittor as jt

__all__ = [
    "is_main_process",
    "synchronize",
    "get_world_size",
    "get_rank",
    "get_local_rank",
    "get_local_size",
    "time_synchronized",
    "gather",
    "all_gather",
]


_LOCAL_PROCESS_GROUP = None


def _safe_call(attr, default=None):
    try:
        if callable(attr):
            return attr()
        return attr
    except Exception:
        return default


def get_world_size() -> int:
    return int(_safe_call(getattr(jt, "world_size", None), 1) or 1)


def get_rank() -> int:
    return int(_safe_call(getattr(jt, "rank", None), 0) or 0)


def get_local_rank() -> int:
    return get_rank()


def get_local_size() -> int:
    return get_world_size()


def is_main_process() -> bool:
    return get_rank() == 0


def synchronize():
    if get_world_size() <= 1:
        return
    sync_fn = getattr(jt, "sync_all", None) or getattr(jt, "sync", None)
    if callable(sync_fn):
        sync_fn()


@functools.lru_cache()
def _get_global_gloo_group():
    return None


def _serialize_to_tensor(data):
    buffer = pickle.dumps(data)
    arr = np.frombuffer(buffer, dtype=np.uint8)
    return arr


def all_gather(data, group=None):
    if get_world_size() == 1:
        return [data]
    raise NotImplementedError("Jittor all_gather is not implemented in this repo.")


def gather(data, dst=0, group=None):
    if get_world_size() == 1:
        return [data]
    raise NotImplementedError("Jittor gather is not implemented in this repo.")


def shared_random_seed():
    ints = np.random.randint(2**31)
    all_ints = all_gather(ints)
    return all_ints[0]


def time_synchronized():
    sync_fn = getattr(jt, "sync_all", None) or getattr(jt, "sync", None)
    if callable(sync_fn):
        sync_fn()
    return time.time()
