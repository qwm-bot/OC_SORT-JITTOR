#!/usr/bin/env python3
# -*- coding:utf-8 -*-

from loguru import logger

__all__ = ["launch"]


def launch(
    main_func,
    num_gpus_per_machine,
    num_machines=1,
    machine_rank=0,
    backend="nccl",
    dist_url=None,
    args=(),
):
    if num_machines * num_gpus_per_machine > 1:
        logger.warning("Distributed launch is not implemented in this Jittor port. Running single process.")
    main_func(*args)
