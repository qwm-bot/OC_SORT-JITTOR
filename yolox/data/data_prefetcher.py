#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import random

from yolox.utils import synchronize


def random_resize(data_loader, exp, epoch, rank, is_distributed):
    if is_distributed:
        synchronize()

    if rank == 0:
        if epoch > exp.max_epoch - 10:
            size = exp.input_size
        else:
            size = random.randint(*exp.random_size)
            size = int(32 * size)
    else:
        size = exp.input_size[0]

    if is_distributed:
        synchronize()

    input_size = data_loader.change_input_dim(multiple=size, random_range=None)
    return input_size


class DataPrefetcher:
    def __init__(self, loader):
        self.loader = iter(loader)
        self.next_input = None
        self.next_target = None
        self.preload()

    def preload(self):
        try:
            self.next_input, self.next_target, _, _ = next(self.loader)
        except StopIteration:
            self.next_input = None
            self.next_target = None

    def next(self):
        input_ = self.next_input
        target = self.next_target
        self.preload()
        return input_, target
