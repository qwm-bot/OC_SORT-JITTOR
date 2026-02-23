#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import pickle
from collections import OrderedDict

import jittor as jt
import jittor.nn as nn

from .dist import get_world_size

ASYNC_NORM = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)

__all__ = [
    "get_async_norm_states",
    "pyobj2tensor",
    "tensor2pyobj",
    "all_reduce",
    "all_reduce_norm",
]


def get_async_norm_states(module):
    async_norm_states = OrderedDict()
    named_modules = getattr(module, "named_modules", None)
    if named_modules is None:
        return async_norm_states
    for name, child in named_modules():
        if isinstance(child, ASYNC_NORM):
            for k, v in child.state_dict().items():
                async_norm_states[".".join([name, k])] = v
    return async_norm_states


def pyobj2tensor(pyobj):
    storage = pickle.dumps(pyobj)
    arr = jt.array(list(storage)).astype(jt.uint8)
    return arr


def tensor2pyobj(tensor):
    if hasattr(tensor, "numpy"):
        data = bytes(tensor.numpy().tolist())
    else:
        data = bytes(tensor)
    return pickle.loads(data)


def all_reduce(py_dict, op="sum", group=None):
    world_size = get_world_size()
    if world_size == 1:
        return py_dict
    raise NotImplementedError("Jittor distributed all_reduce is not implemented in this repo.")


def all_reduce_norm(module):
    states = get_async_norm_states(module)
    if not states:
        return
    states = all_reduce(states, op="mean")
    if hasattr(module, "load_state_dict"):
        module.load_state_dict(states, strict=False)
    elif hasattr(module, "load_parameters"):
        module.load_parameters(states)
