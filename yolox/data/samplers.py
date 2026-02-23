#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import itertools
from typing import Optional

import numpy as np

from yolox.utils import get_world_size, get_rank


class YoloBatchSampler:
    def __init__(self, sampler, batch_size, drop_last, input_dimension=None, mosaic=True):
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.input_dim = input_dimension
        self.new_input_dim = None
        self.mosaic = mosaic

    def __iter__(self):
        self.__set_input_dim()
        batch = []
        for idx in self.sampler:
            batch.append((self.input_dim, idx, self.mosaic))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
                self.__set_input_dim()
        if batch and not self.drop_last:
            yield batch

    def __len__(self):
        length = len(self.sampler) // self.batch_size
        if not self.drop_last and len(self.sampler) % self.batch_size != 0:
            length += 1
        return length

    def __set_input_dim(self):
        if self.new_input_dim is not None:
            self.input_dim = (self.new_input_dim[0], self.new_input_dim[1])
            self.new_input_dim = None


class InfiniteSampler:
    def __init__(
        self,
        size: int,
        shuffle: bool = True,
        seed: Optional[int] = 0,
        rank=0,
        world_size=1,
    ):
        self._size = size
        assert size > 0
        self._shuffle = shuffle
        self._seed = int(seed)

        self._rank = get_rank() if world_size == 1 else rank
        self._world_size = get_world_size() if world_size == 1 else world_size

    def __iter__(self):
        start = self._rank
        indices = self._indices_once()
        yield from itertools.islice(indices, start, None, self._world_size)

    def _indices_once(self):
        rng = np.random.RandomState(self._seed)
        if self._shuffle:
            return rng.permutation(self._size)
        return np.arange(self._size)

    def __len__(self):
        return self._size // self._world_size
