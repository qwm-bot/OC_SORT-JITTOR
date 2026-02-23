#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import jittor as jt
import jittor.nn as nn

from copy import deepcopy

__all__ = [
    "fuse_conv_and_bn",
    "fuse_model",
    "get_model_info",
    "replace_module",
]


def get_model_info(model, tsize):
    try:
        total = 0
        for p in model.parameters():
            total += int(p.numel())
        params = total / 1e6
        info = "Params: {:.2f}M".format(params)
    except Exception:
        info = "Params: N/A"
    return info


def fuse_conv_and_bn(conv, bn):
    fusedconv = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        groups=conv.groups,
        bias=True,
    )
    try:
        w_conv = conv.weight
        w_bn = bn.weight / jt.sqrt(bn.eps + bn.running_var)
        w_bn = jt.diag(w_bn)
        fused_w = jt.matmul(w_bn, w_conv.view(conv.out_channels, -1)).view(
            fusedconv.weight.shape
        )
        fusedconv.weight.assign(fused_w)

        if conv.bias is None:
            b_conv = jt.zeros(conv.weight.size(0))
        else:
            b_conv = conv.bias
        b_bn = bn.bias - bn.weight * bn.running_mean / jt.sqrt(bn.running_var + bn.eps)
        fused_b = jt.matmul(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn
        fusedconv.bias.assign(fused_b)
    except Exception:
        return conv
    return fusedconv


def fuse_model(model):
    try:
        from yolox.models.network_blocks import BaseConv
    except Exception:
        return model

    for m in model.modules():
        if type(m) is BaseConv and hasattr(m, "bn"):
            try:
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                delattr(m, "bn")
                m.forward = m.fuseforward
            except Exception:
                continue
    return model


def replace_module(module, replaced_module_type, new_module_type, replace_func=None):
    def default_replace_func(replaced_module_type, new_module_type):
        return new_module_type()

    if replace_func is None:
        replace_func = default_replace_func

    model = module
    if isinstance(module, replaced_module_type):
        model = replace_func(replaced_module_type, new_module_type)
    else:
        for name, child in module.named_children():
            new_child = replace_module(child, replaced_module_type, new_module_type)
            if new_child is not child:
                model.add_module(name, new_child)

    return model
