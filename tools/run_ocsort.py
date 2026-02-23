from loguru import logger

import jittor as jt
import jittor.nn as nn
from yolox.utils import get_world_size, get_rank

from yolox.core import launch
from yolox.exp import get_exp
from yolox.data import get_yolox_datadir
from yolox.utils import configure_nccl, fuse_model, get_model_info, setup_logger
from yolox.evaluators import MOTEvaluator, MOTEvaluatorPublic
from utils.args import make_parser

import os
import random
import warnings
import glob
import numpy as np
import motmetrics as mmp
from collections import OrderedDict
from pathlib import Path
import tempfile


def _get_jittor_device_count() -> int:
    if not jt.has_cuda:
        return 0
    if hasattr(jt, "core") and hasattr(jt.core, "get_device_count"):
        return int(jt.core.get_device_count())
    if hasattr(jt, "compiler") and hasattr(jt.compiler, "has_cuda") and jt.compiler.has_cuda:
        return 1
    return 0


def load_pth_to_jt(model, ckpt_file):
    """
    将 PyTorch 保存的 checkpoint 加载到 Jittor 模型中
    支持处理 module. 前缀和 state_dict/model 键名
    """
    logger.info("Loading checkpoint: {}".format(ckpt_file))

    if not os.path.isfile(ckpt_file):
        raise FileNotFoundError("Checkpoint not found: {}".format(ckpt_file))

    # 优先使用 Jittor 原生的 PyTorch 权重解析器（不依赖 torch import）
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
                ck = load_pytorch(tmp_alias.name)
            finally:
                if os.path.exists(tmp_alias.name):
                    os.remove(tmp_alias.name)
        else:
            ck = load_pytorch(ckpt_file)

        if ck is None:
            raise RuntimeError("load_pytorch returned None")
    except Exception as e:
        # 回退到 jt.load（适用于 jittor 保存格式及部分 pytorch 后缀）
        logger.warning("load_pytorch failed, fallback to jt.load: {}".format(e))
        ck = jt.load(ckpt_file)
    
    # 提取 state_dict
    if isinstance(ck, dict):
        if "state_dict" in ck and isinstance(ck.get("state_dict"), dict):
            sd = ck["state_dict"]
        elif "model" in ck and isinstance(ck.get("model"), dict):
            sd = ck["model"]
        else:
            sd = ck
    else:
        sd = ck

    if not isinstance(sd, dict):
        raise RuntimeError(
            "Unsupported checkpoint structure from {} (type: {})".format(
                ckpt_file, type(sd).__name__
            )
        )
    
    logger.info("Converting checkpoint state_dict to Jittor format...")
    
    # 转换为 Jittor 兼容的格式
    new_sd = {}
    for k, v in sd.items():
        # 移除 "module." 前缀（来自 DataParallel/DDP 包装）
        nk = k.replace("module.", "")
        
        # 转换为 numpy 数组（Jittor 加载参数使用 numpy 格式）
        if hasattr(v, "cpu") and hasattr(v, "detach"):
            v_np = v.cpu().detach().numpy()
        elif hasattr(v, "numpy"):
            v_np = v.numpy()
        else:
            v_np = v
        
        new_sd[nk] = v_np
    
    # 尝试加载到 Jittor 模型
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
    
    return model


def compare_dataframes(gts, ts):
    accs = []
    names = []
    for k, tsacc in ts.items():
        if k in gts:       
            print(k)     
            logger.info('Comparing {}...'.format(k))
            os.makedirs("results_log", exist_ok=True)
            vflag = open("results_log/eval_{}.txt".format(k), 'w')
            accs.append(mmp.utils.compare_to_groundtruth(gts[k], tsacc, 'iou', distth=0.5, vflag=vflag))
            names.append(k)
            vflag.close()
        else:
            logger.warning('No ground truth for {}, skipping.'.format(k))

    return accs, names


def _collect_gt_files(results_folder, gt_type):
    ts_track_files = [
        f
        for f in glob.glob(os.path.join(results_folder, "*.txt"))
        if ("detections" not in f and not os.path.basename(f).startswith("eval"))
    ]
    seq_names = [os.path.splitext(os.path.basename(f))[0] for f in ts_track_files]

    data_root = get_yolox_datadir()
    candidate_roots = [
        os.path.join(data_root, "mot", "train"),
        os.path.join(data_root, "MOT17", "train"),
        os.path.join("datasets", "mot", "train"),
        os.path.join("datasets", "MOT17", "train"),
    ]

    gt_files = []
    for seq in seq_names:
        for root in candidate_roots:
            for gt_name in ("gt{}.txt".format(gt_type), "gt.txt"):
                gt_path = os.path.join(root, seq, "gt", gt_name)
                if os.path.isfile(gt_path):
                    gt_files.append(gt_path)
                    break
            if gt_files and os.path.basename(os.path.dirname(os.path.dirname(gt_files[-1]))) == seq:
                break

    if len(gt_files) == 0:
        for root in candidate_roots:
            gt_files.extend(glob.glob(os.path.join(root, "*/gt/gt{}.txt".format(gt_type))))
        if len(gt_files) == 0:
            for root in candidate_roots:
                gt_files.extend(glob.glob(os.path.join(root, "*/gt/gt.txt")))

    return sorted(list(set(gt_files))), ts_track_files, data_root

@logger.catch
def main(exp, args, num_gpu):
    # 1. 设置随机种子 & 分布式配置
    # 如果用户指定了随机种子，则通过 Python 和 jittor 固定随机性。
    # 在分布式/多卡环境中，仍需保证每个进程的 seed 管理一致。
    if args.seed is not None:
        random.seed(args.seed)
        jt.manual_seed(args.seed)
        warnings.warn(
            "You have chosen to seed testing. This will turn on the deterministic setting, "
        )
    
    # 判断是否为分布式运行（多卡）
    is_distributed = num_gpu > 1

    rank = args.local_rank
    
    # 启用 CUDA 推理（如果Jittor编译支持CUDA）
    if jt.has_cuda:
        jt.flags.use_cuda = 1
    
    # 2. 初始化数据集 & 输出路径
    # 根据实验配置中的 val_ann 判断当前评估使用的注释类型（MOT17 的 val/train/test 或 MOT20），
    # 并据此决定序列名（用于构建输出路径）以及匹配 ground-truth 文件的后缀（gt_type）。
    """
        This is for MOT17/MOT20 data configuration
    """
    if exp.val_ann == 'val_half.json':
        gt_type = '_val_half'
        seqs = "MOT17-val"
    elif exp.val_ann == "train_half.json":
        gt_type = '_train_half'
        seqs = "MOT17-train_half"
    elif exp.val_ann == "test.json": 
        gt_type = ''
        seqs = "MOT20-test" if args.mot20 else "MOT17-test"
    else:
        assert 0

    result_folder = "{}_test_results".format(args.expn) if args.test else "{}_results".format(args.expn)
    file_name = os.path.join(exp.output_dir, seqs, result_folder)

    # 7. 创建结果保存文件夹（在所有进程前端由 rank 0 创建）
    if rank == 0:
        os.makedirs(file_name, exist_ok=True)

    # 3. 设置日志器 & 记录日志
    # 使用 setup_logger 将日志写入到输出目录下的 val_log.txt，distributed_rank 用于区分多卡进程。
    setup_logger(file_name, distributed_rank=rank, filename="val_log.txt", mode="a")
    logger.info("Args: {}".format(args))

    # 4. 更新模型配置参数（支持通过命令行覆盖实验文件中的默认设置）
    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    # 5. 构建模型（从 exp 中实例化网络结构），并创建验证数据加载器
    model = exp.get_model()
    logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))
    val_loader = exp.get_eval_loader(args.batch_size, is_distributed, args.test)

    if not args.public:
        evaluator = MOTEvaluator(
            args=args,
            dataloader=val_loader,
            img_size=exp.test_size,
            confthre=exp.test_conf,
            nmsthre=exp.nmsthre,
            num_classes=exp.num_classes,
            )
    else:
        evaluator = MOTEvaluatorPublic(
            args=args,
            dataloader=val_loader,
            img_size=exp.test_size,
            confthre=exp.test_conf,
            nmsthre=exp.nmsthre,
            num_classes=exp.num_classes,
            )

    # 将模型移动到 GPU（如果可用）并进入 eval 模式
    if jt.has_cuda:
        jt.flags.use_cuda = 1
    model.eval()

    # 5.加载模型权重：如果不是 speed/trt 模式，则从 ckpt 文件恢复权重
    if not args.speed and not args.trt:
        if args.ckpt is None:
            ckpt_file = os.path.join(file_name, "best_ckpt.pth.tar")
        else:
            ckpt_file = args.ckpt
        logger.info("loading checkpoint: {}".format(ckpt_file))
        # 使用转换函数加载 PyTorch checkpoint 到 Jittor 模型
        model = load_pth_to_jt(model, ckpt_file)
        logger.info("loaded checkpoint done.")

    # Jittor 中没有 DDP，单机多卡通过 jt.flags.use_cuda 自动处理
    # 如需分布式，可在此扩展

    # 可选的模型融合：对一部分层进行融合以加速推理
    if args.fuse:
        logger.info("\tFusing model...")
        model = fuse_model(model)

    # 6. 可选：加载 TensorRT 模型
    # Jittor 目前不支持 TensorRT，此参数暂不可用
    if args.trt:
        logger.warning("TensorRT is not supported in Jittor version, using standard inference instead.")
        args.trt = False

    trt_file = None
    decoder = None

    # 7. 创建结果保存文件夹（用于保存每个序列的跟踪结果文本文件）
    results_folder = os.path.join(file_name, "data")
    os.makedirs(results_folder, exist_ok=True)

    # 8. 评估器：运行 evaluate_ocsort
    # 该函数负责逐帧调用模型进行检测，并将检测结果传入跟踪器（OCSort），
    # 跟踪器会在内部进行状态更新、ID 分配并将每帧的跟踪结果输出为 MOT 格式的 txt 文件到 results_folder。
    *_, summary = evaluator.evaluate_ocsort(
        model, is_distributed, args.fp16, trt_file, decoder, exp.test_size, results_folder
    )

    # 10. 打印 & 记录评估总结（evaluate_ocsort 返回的 summary）
    logger.info("\n" + summary)
 
    # 9. 计算 MOT 指标
    # 使用 motmetrics 库读取 ground-truth（gtfiles）和本次评测产生的结果（tsfiles），
    # 通过 compare_to_groundtruth 比较每个序列的 detections 与 ground-truth，生成 accs
    # 随后调用 mh.compute_many 计算多种指标（recall/precision/MOTA/MOTP/ID switches/fragmentations 等），
    # 并按 MOTChallenge 的格式渲染输出 summary。
    mmp.lap.default_solver = 'lap'
    print('gt_type', gt_type)
    gtfiles, tsfiles, data_root = _collect_gt_files(results_folder, gt_type)
    logger.info('Using YOLOX_DATADIR={}'.format(data_root))
    print('gt_files', gtfiles)

    logger.info('Found {} groundtruths and {} test files.'.format(len(gtfiles), len(tsfiles)))
    logger.info('Available LAP solvers {}'.format(mmp.lap.available_solvers))
    logger.info('Default LAP solver \'{}\''.format(mmp.lap.default_solver))
    logger.info('Loading files.')
    
    gt = OrderedDict([(Path(f).parts[-3], mmp.io.loadtxt(f, fmt='mot15-2D', min_confidence=1)) for f in gtfiles])
    ts = OrderedDict([(os.path.splitext(Path(f).parts[-1])[0], mmp.io.loadtxt(f, fmt='mot15-2D', min_confidence=-1)) for f in tsfiles if "detections" not in f])    
    
    mh = mmp.metrics.create()    
    accs, names = compare_dataframes(gt, ts)
    
    logger.info('Running metrics')
    metrics = ['recall', 'precision', 'num_unique_objects', 'mostly_tracked',
               'partially_tracked', 'mostly_lost', 'num_false_positives', 'num_misses',
               'num_switches', 'num_fragmentations', 'mota', 'motp', 'num_objects']
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    div_dict = {
        'num_objects': ['num_false_positives', 'num_misses', 'num_switches', 'num_fragmentations'],
        'num_unique_objects': ['mostly_tracked', 'partially_tracked', 'mostly_lost']}
    for divisor in div_dict:
        for divided in div_dict[divisor]:
            summary[divided] = (summary[divided] / summary[divisor])
    fmt = mh.formatters
    change_fmt_list = ['num_false_positives', 'num_misses', 'num_switches', 'num_fragmentations', 'mostly_tracked',
                       'partially_tracked', 'mostly_lost']
    for k in change_fmt_list:
        fmt[k] = fmt['mota']
    print(mmp.io.render_summary(summary, formatters=fmt, namemap=mmp.io.motchallenge_metric_names))

    metrics = mmp.metrics.motchallenge_metrics + ['num_objects']
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    print(mmp.io.render_summary(summary, formatters=mh.formatters, namemap=mmp.io.motchallenge_metric_names))
    # 10. 完成并记录
    logger.info('Completed')


if __name__ == "__main__":
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)
    exp.output_dir = args.output_dir

    if not args.expn:
        args.expn = exp.exp_name

    available_gpu = _get_jittor_device_count()
    num_gpu = available_gpu if args.devices is None else args.devices
    assert num_gpu <= available_gpu

    launch(
        main,
        num_gpu,
        args.num_machines,
        args.machine_rank,
        backend=args.dist_backend,
        dist_url=args.dist_url,
        args=(exp, args, num_gpu),
    )
