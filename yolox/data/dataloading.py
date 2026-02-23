#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
import random

import numpy as np

from .samplers import YoloBatchSampler


def get_yolox_datadir():
    yolox_datadir = os.getenv("YOLOX_DATADIR", None)
    if yolox_datadir is None:
        import yolox

        """ yolox_path = os.path.dirname(os.path.dirname(yolox.__file__))
        yolox_datadir = os.path.join(yolox_path, "datasets") """
        yolox_datadir = "/mnt/d/OC_SORT/OC_SORT/datasets"  # 数据集路径
    return yolox_datadir


def default_collate(batch):
    items = list(zip(*batch))
    collated = []
    for group in items:
        if isinstance(group[0], np.ndarray):
            collated.append(np.stack(group, axis=0))
        else:
            collated.append(list(group))
    return collated


class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, sampler=None, batch_sampler=None, drop_last=False, **kwargs):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.sampler = sampler

        if batch_sampler is None:
            if sampler is None:
                indices = list(range(len(self.dataset)))
                if shuffle:
                    random.shuffle(indices)
                sampler = indices
            batch_sampler = YoloBatchSampler(
                sampler,
                self.batch_size,
                self.drop_last,
                input_dimension=self.dataset.input_dim,
            )

        self.batch_sampler = batch_sampler
        self.collate_fn = kwargs.get("collate_fn", default_collate)

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for batch in self.batch_sampler:
            batch_items = [self.dataset[idx] for idx in batch]
            yield self.collate_fn(batch_items)

    def close_mosaic(self):
        if hasattr(self.batch_sampler, "mosaic"):
            self.batch_sampler.mosaic = False

    def change_input_dim(self, multiple=32, random_range=(10, 19)):
        if random_range is None:
            size = 1
        else:
            size = random.randint(*random_range)

        if isinstance(multiple, int):
            size = (size * multiple, size * multiple)
        else:
            size = (size * multiple[0], size * multiple[1])

        self.batch_sampler.new_input_dim = size

        return size
