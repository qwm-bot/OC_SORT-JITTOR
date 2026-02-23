#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import numpy as np
import jittor as jt

from .demo_utils import nms

__all__ = [
    "filter_box",
    "postprocess",
    "bboxes_iou",
    "matrix_iou",
    "adjust_box_anns",
    "xyxy2xywh",
    "xyxy2cxcywh",
]


def _to_numpy(x):
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def filter_box(output, scale_range):
    min_scale, max_scale = scale_range
    w = output[:, 2] - output[:, 0]
    h = output[:, 3] - output[:, 1]
    keep = (w * h > min_scale * min_scale) & (w * h < max_scale * max_scale)
    return output[keep]


def _batched_nms(boxes, scores, class_ids, nms_thre):
    keep = []
    for cls in np.unique(class_ids):
        idxs = np.where(class_ids == cls)[0]
        if idxs.size == 0:
            continue
        keep_cls = nms(boxes[idxs], scores[idxs], nms_thre)
        keep.extend(idxs[keep_cls].tolist())
    return np.array(keep, dtype=np.int64)


def postprocess(prediction, num_classes, conf_thre=0.7, nms_thre=0.45):
    prediction_np = _to_numpy(prediction).copy()
    box_corner = np.zeros_like(prediction_np)
    box_corner[:, :, 0] = prediction_np[:, :, 0] - prediction_np[:, :, 2] / 2
    box_corner[:, :, 1] = prediction_np[:, :, 1] - prediction_np[:, :, 3] / 2
    box_corner[:, :, 2] = prediction_np[:, :, 0] + prediction_np[:, :, 2] / 2
    box_corner[:, :, 3] = prediction_np[:, :, 1] + prediction_np[:, :, 3] / 2
    prediction_np[:, :, :4] = box_corner[:, :, :4]

    output = [None for _ in range(len(prediction_np))]
    for i, image_pred in enumerate(prediction_np):
        if image_pred.shape[0] == 0:
            continue

        class_conf = np.max(image_pred[:, 5 : 5 + num_classes], axis=1, keepdims=True)
        class_pred = np.argmax(image_pred[:, 5 : 5 + num_classes], axis=1, keepdims=True)

        conf_mask = (image_pred[:, 4] * class_conf.squeeze() >= conf_thre)
        detections = np.concatenate(
            (image_pred[:, :5], class_conf, class_pred.astype(np.float32)), axis=1
        )
        detections = detections[conf_mask]
        if detections.shape[0] == 0:
            continue

        nms_out_index = _batched_nms(
            detections[:, :4],
            detections[:, 4] * detections[:, 5],
            detections[:, 6],
            nms_thre,
        )
        detections = detections[nms_out_index]
        output[i] = detections

    return output


def bboxes_iou(bboxes_a, bboxes_b, xyxy=True):
    if bboxes_a.shape[1] != 4 or bboxes_b.shape[1] != 4:
        raise IndexError

    if isinstance(bboxes_a, jt.Var) or isinstance(bboxes_b, jt.Var):
        if not isinstance(bboxes_a, jt.Var):
            bboxes_a = jt.array(bboxes_a)
        if not isinstance(bboxes_b, jt.Var):
            bboxes_b = jt.array(bboxes_b)

        if xyxy:
            tl = jt.maximum(bboxes_a[:, None, :2], bboxes_b[:, :2])
            br = jt.minimum(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
            area_a = jt.prod(bboxes_a[:, 2:] - bboxes_a[:, :2], 1)
            area_b = jt.prod(bboxes_b[:, 2:] - bboxes_b[:, :2], 1)
        else:
            tl = jt.maximum(
                (bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2),
                (bboxes_b[:, :2] - bboxes_b[:, 2:] / 2),
            )
            br = jt.minimum(
                (bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2),
                (bboxes_b[:, :2] + bboxes_b[:, 2:] / 2),
            )

            area_a = jt.prod(bboxes_a[:, 2:], 1)
            area_b = jt.prod(bboxes_b[:, 2:], 1)
        en = (tl < br).astype(tl.dtype).prod(dim=2)
        area_i = jt.prod(br - tl, 2) * en
        return area_i / (area_a[:, None] + area_b - area_i + 1e-16)

    bboxes_a = np.asarray(bboxes_a)
    bboxes_b = np.asarray(bboxes_b)
    if xyxy:
        tl = np.maximum(bboxes_a[:, None, :2], bboxes_b[:, :2])
        br = np.minimum(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
        area_a = np.prod(bboxes_a[:, 2:] - bboxes_a[:, :2], 1)
        area_b = np.prod(bboxes_b[:, 2:] - bboxes_b[:, :2], 1)
    else:
        tl = np.maximum(
            (bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2),
            (bboxes_b[:, :2] - bboxes_b[:, 2:] / 2),
        )
        br = np.minimum(
            (bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2),
            (bboxes_b[:, :2] + bboxes_b[:, 2:] / 2),
        )
        area_a = np.prod(bboxes_a[:, 2:], 1)
        area_b = np.prod(bboxes_b[:, 2:], 1)

    en = (tl < br).astype(tl.dtype).prod(axis=2)
    area_i = np.prod(br - tl, 2) * en
    return area_i / (area_a[:, None] + area_b - area_i + 1e-16)


def matrix_iou(a, b):
    lt = np.maximum(a[:, np.newaxis, :2], b[:, :2])
    rb = np.minimum(a[:, np.newaxis, 2:], b[:, 2:])

    area_i = np.prod(rb - lt, axis=2) * (lt < rb).all(axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return area_i / (area_a[:, np.newaxis] + area_b - area_i + 1e-12)


def adjust_box_anns(bbox, scale_ratio, padw, padh, w_max, h_max):
    bbox[:, 0::2] = bbox[:, 0::2] * scale_ratio + padw
    bbox[:, 1::2] = bbox[:, 1::2] * scale_ratio + padh
    return bbox


def xyxy2xywh(bboxes):
    bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 0]
    bboxes[:, 3] = bboxes[:, 3] - bboxes[:, 1]
    return bboxes


def xyxy2cxcywh(bboxes):
    bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 0]
    bboxes[:, 3] = bboxes[:, 3] - bboxes[:, 1]
    bboxes[:, 0] = bboxes[:, 0] + bboxes[:, 2] * 0.5
    bboxes[:, 1] = bboxes[:, 1] + bboxes[:, 3] * 0.5
    return bboxes
