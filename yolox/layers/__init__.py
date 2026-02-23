#!/usr/bin/env python3
# -*- coding:utf-8 -*-

try:
	from .fast_coco_eval_api import COCOeval_opt
except Exception:
	COCOeval_opt = None

__all__ = ["COCOeval_opt"]
