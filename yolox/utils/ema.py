#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import math
from copy import deepcopy

import jittor as jt
import jittor.nn as nn


def is_parallel(model):
    return hasattr(model, "module")


def copy_attr(a, b, include=(), exclude=()):
    for k, v in b.__dict__.items():
        if (len(include) and k not in include) or k.startswith("_") or k in exclude:
            continue
        setattr(a, k, v)


def _is_floating(v):
    try:
        return v.dtype in (jt.float16, jt.float32, jt.float64)
    except Exception:
        return False


class ModelEMA:
    def __init__(self, model, decay=0.9999, updates=0):
        self.ema = deepcopy(model.module if is_parallel(model) else model)
        self.ema.eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))
        for p in self.ema.parameters():
            if hasattr(p, "stop_grad"):
                p.stop_grad()

    def update(self, model):
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.module.state_dict() if is_parallel(model) else model.state_dict()
        esd = self.ema.state_dict()
        for k, v in esd.items():
            if _is_floating(v):
                esd[k] = v * d + (1.0 - d) * msd[k]
        if hasattr(self.ema, "load_state_dict"):
            self.ema.load_state_dict(esd)
        elif hasattr(self.ema, "load_parameters"):
            self.ema.load_parameters(esd)

    def update_attr(self, model, include=(), exclude=("process_group", "reducer")):
        copy_attr(self.ema, model, include, exclude)
