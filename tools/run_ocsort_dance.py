#!/usr/bin/env python3
# -*- coding:utf-8 -*-

from loguru import logger

import importlib.util
import os
import random
import warnings
import glob
from collections import OrderedDict
from pathlib import Path
import tempfile

import jittor as jt
import motmetrics as mm
from yolox.data import get_yolox_datadir

from utils.args import make_parser


def get_exp(exp_file=None, exp_name=None):
    if exp_file is None:
        from yolox.exp import Exp
        return Exp()

    exp_file = os.path.abspath(exp_file)
    module_name = os.path.splitext(os.path.basename(exp_file))[0]
    spec = importlib.util.spec_from_file_location(module_name, exp_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load exp file: {exp_file}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Exp"):
        raise RuntimeError(f"Exp class not found in: {exp_file}")

    return module.Exp()


def setup_logger(log_dir, filename="val_log.txt"):
    os.makedirs(log_dir, exist_ok=True)
    logger.remove()
    logger.add(os.path.join(log_dir, filename), mode="a")
    logger.add(lambda msg: print(msg, end=""))


def get_model_info(model):
    return model.__class__.__name__


def set_jittor_seed(seed):
    try:
        jt.set_global_seed(seed)
    except Exception:
        try:
            jt.misc.set_global_seed(seed)
        except Exception:
            pass


def load_model_weights(model, ckpt_file):
    logger.info("Loading checkpoint: {}".format(ckpt_file))

    if not os.path.isfile(ckpt_file):
        raise FileNotFoundError("Checkpoint not found: {}".format(ckpt_file))

    # 原始写法（仅支持 jittor 原生权重，读取 pytorch .pth.tar 会报 persistent id 错误）
    # ckpt = jt.load(ckpt_file)

    # 修改：优先使用 jittor 的 PyTorch 权重解析器，失败时再回退 jt.load
    try:
        from jittor_utils.load_pytorch import load_pytorch

        if ckpt_file.endswith(".pth.tar"):
            tmp_alias = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
            tmp_alias.close()
            try:
                try:
                    os.remove(tmp_alias.name)
                    os.symlink(os.path.abspath(ckpt_file), tmp_alias.name)
                except Exception:
                    import shutil
                    shutil.copyfile(ckpt_file, tmp_alias.name)
                ckpt = load_pytorch(tmp_alias.name)
            finally:
                if os.path.exists(tmp_alias.name):
                    os.remove(tmp_alias.name)
        else:
            ckpt = load_pytorch(ckpt_file)

        if ckpt is None:
            raise RuntimeError("load_pytorch returned None")
    except Exception as e:
        logger.warning("load_pytorch failed, fallback to jt.load: {}".format(e))
        ckpt = jt.load(ckpt_file)

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt.get("state_dict"), dict):
            sd = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt.get("model"), dict):
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        sd = ckpt

    if not isinstance(sd, dict):
        raise RuntimeError(
            "Unsupported checkpoint structure from {} (type: {})".format(
                ckpt_file, type(sd).__name__
            )
        )

    # 兼容 module. 前缀与 numpy 参数格式
    new_sd = {}
    for k, v in sd.items():
        nk = k.replace("module.", "")
        if hasattr(v, "cpu") and hasattr(v, "detach"):
            v_np = v.cpu().detach().numpy()
        elif hasattr(v, "numpy"):
            v_np = v.numpy()
        else:
            v_np = v
        new_sd[nk] = v_np

    try:
        model.load_state_dict(new_sd)
        logger.info("Successfully loaded checkpoint using load_state_dict()")
    except Exception as e1:
        logger.debug("load_state_dict failed, trying load_parameters: {}".format(e1))
        try:
            model.load_parameters(new_sd)
            logger.info("Successfully loaded checkpoint using load_parameters()")
        except Exception as e2:
            logger.error("Failed with both methods. Error 1: {}".format(e1))
            logger.error("Error 2: {}".format(e2))
            raise RuntimeError("Failed to load converted checkpoint into Jittor model")


def compare_dataframes(gts, ts):
    accs = []
    names = []
    for k, tsacc in ts.items():
        if k in gts:
            logger.info("Comparing {}...".format(k))
            accs.append(mm.utils.compare_to_groundtruth(gts[k], tsacc, "iou", distth=0.5))
            names.append(k)
        else:
            logger.warning("No ground truth for {}, skipping.".format(k))

    return accs, names


def _collect_dance_eval_files(results_folder):
    tsfiles = [
        f for f in glob.glob(os.path.join(results_folder, "*.txt"))
        if (not os.path.basename(f).startswith("eval") and "detections" not in os.path.basename(f))
    ]
    seq_names = [os.path.splitext(Path(f).name)[0] for f in tsfiles]

    data_root = get_yolox_datadir()
    candidate_roots = [
        os.path.join(data_root, "dancetrack", "val"),
        os.path.join("datasets", "dancetrack", "val"),
    ]

    gtfiles = []
    for seq in seq_names:
        for root in candidate_roots:
            gt_path = os.path.join(root, seq, "gt", "gt.txt")
            if os.path.isfile(gt_path):
                gtfiles.append(gt_path)
                break

    if len(gtfiles) == 0:
        for root in candidate_roots:
            gtfiles.extend(glob.glob(os.path.join(root, "*/gt/gt.txt")))

    return sorted(list(set(gtfiles))), tsfiles, data_root


def _run_tracking_eval(results_folder):
    mm.lap.default_solver = "lap"
    gtfiles, tsfiles, data_root = _collect_dance_eval_files(results_folder)
    logger.info("Using YOLOX_DATADIR={}".format(data_root))
    logger.info("gt_files {}".format(gtfiles))

    logger.info("Found {} groundtruths and {} test files.".format(len(gtfiles), len(tsfiles)))
    logger.info("Available LAP solvers {}".format(mm.lap.available_solvers))
    logger.info("Default LAP solver '{}'".format(mm.lap.default_solver))
    logger.info("Loading files.")

    gt = OrderedDict([
        (Path(f).parts[-3], mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=1))
        for f in gtfiles
    ])
    ts = OrderedDict([
        (os.path.splitext(Path(f).parts[-1])[0], mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=-1))
        for f in tsfiles
    ])

    mh = mm.metrics.create()
    accs, names = compare_dataframes(gt, ts)

    logger.info("Running metrics")
    metrics = [
        "recall", "precision", "num_unique_objects", "mostly_tracked",
        "partially_tracked", "mostly_lost", "num_false_positives", "num_misses",
        "num_switches", "num_fragmentations", "mota", "motp", "num_objects"
    ]
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    div_dict = {
        "num_objects": ["num_false_positives", "num_misses", "num_switches", "num_fragmentations"],
        "num_unique_objects": ["mostly_tracked", "partially_tracked", "mostly_lost"],
    }
    for divisor in div_dict:
        for divided in div_dict[divisor]:
            summary[divided] = (summary[divided] / summary[divisor])
    fmt = mh.formatters
    change_fmt_list = [
        "num_false_positives", "num_misses", "num_switches", "num_fragmentations",
        "mostly_tracked", "partially_tracked", "mostly_lost",
    ]
    for k in change_fmt_list:
        fmt[k] = fmt["mota"]
    print(mm.io.render_summary(summary, formatters=fmt, namemap=mm.io.motchallenge_metric_names))

    metrics = mm.metrics.motchallenge_metrics + ["num_objects"]
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))


def main(exp, args):
    # 原始脚本未显式设置 jt.flags.use_cuda，可能导致在 CPU 上推理（速度非常慢）
    # 修改：根据 --device 显式设置执行设备，并输出日志确认
    if str(args.device).lower() == "gpu":
        if jt.has_cuda:
            jt.flags.use_cuda = 1
            logger.info("Running with Jittor CUDA backend (jt.flags.use_cuda=1)")
        else:
            logger.warning("--device gpu is set but CUDA is unavailable, fallback to CPU.")
            jt.flags.use_cuda = 0
    else:
        jt.flags.use_cuda = 0
        logger.info("Running with Jittor CPU backend (jt.flags.use_cuda=0)")

    if args.seed is not None:
        random.seed(args.seed)
        set_jittor_seed(args.seed)
        warnings.warn(
            "You have chosen to seed testing. This will turn on deterministic settings if supported."
        )

    rank = args.local_rank
    if args.devices not in (None, 1):
        logger.warning("This script currently runs single-process only; --devices={} is ignored.".format(args.devices))
    file_name = os.path.join(exp.output_dir, args.expn)
    if rank == 0:
        os.makedirs(file_name, exist_ok=True)

    result_dir = "{}_test".format(args.expn) if args.test else "{}_val".format(args.expn)
    results_folder = os.path.join(file_name, result_dir)
    os.makedirs(results_folder, exist_ok=True)
    setup_logger(file_name, filename="val_log.txt")
    logger.info("Args: {}".format(args))

    if args.eval_existing:
        logger.info("eval-existing mode enabled: skip inference and evaluate existing results from {}".format(results_folder))
        _run_tracking_eval(results_folder)
        logger.info("Completed")
        return

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    model = exp.get_model()
    logger.info("Model Summary: {}".format(get_model_info(model)))

    try:
        val_loader = exp.get_eval_loader(args.batch_size, False, args.test)
    except Exception as exc:
        logger.error("Failed to build eval loader. The Jittor data pipeline may be incomplete.")
        logger.error("Details: {}".format(exc))
        return

    try:
        from yolox.evaluators import MOTEvaluatorDance as MOTEvaluator
    except Exception as exc:
        logger.error("MOTEvaluatorDance is not available in OC_SORT_JITTOR.")
        logger.error("Details: {}".format(exc))
        return

    evaluator = MOTEvaluator(
        args=args,
        dataloader=val_loader,
        img_size=exp.test_size,
        confthre=exp.test_conf,
        nmsthre=exp.nmsthre,
        num_classes=exp.num_classes,
    )

    model.eval()

    if not args.speed and not args.trt:
        if args.ckpt is None:
            ckpt_file = os.path.join(file_name, "best_ckpt.pkl")
        else:
            ckpt_file = args.ckpt
        logger.info("loading checkpoint")
        load_model_weights(model, ckpt_file)
        logger.info("loaded checkpoint done.")

    if args.fuse:
        logger.warning("Model fusing is not supported in this Jittor script; skipping.")

    if args.trt:
        logger.warning("TensorRT is not supported in this Jittor script; skipping.")
        trt_file = None
        decoder = None
    else:
        trt_file = None
        decoder = None

    # start tracking
    *_, summary = evaluator.evaluate_ocsort(
        model, False, args.fp16, trt_file, decoder, exp.test_size, results_folder
    )

    if args.test:
        return

    logger.info("\n" + summary)

    _run_tracking_eval(results_folder)
    logger.info("Completed")


if __name__ == "__main__":
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.expn:
        args.expn = exp.exp_name

    main(exp, args)
