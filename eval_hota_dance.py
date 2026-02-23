import sys
import os

# 添加本地 trackeval 路径
sys.path.insert(0, r'/home/myunix/OC_SORT_JITTOR')

import trackeval

def main():
    # 默认评估配置
    default_eval_config = trackeval.Evaluator.get_default_eval_config()
    default_eval_config['USE_PARALLEL'] = False
    default_eval_config['PRINT_RESULTS'] = True
    default_eval_config['PRINT_ONLY_COMBINED'] = False
    default_eval_config['OUTPUT_SUMMARY'] = True
    default_eval_config['OUTPUT_DETAILED'] = True

    # 初始化配置
    config = trackeval.utils.init_config({}, default_eval_config, 'Eval')

    # 数据集配置 (使用 MotChallenge2DBox 处理 DanceTrack)
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config['GT_FOLDER'] = r'/mnt/d/OC_SORT/OC_SORT/datasets/dancetrack/val'
    dataset_config['TRACKERS_FOLDER'] = r'/home/myunix/OC_SORT_JITTOR/YOLOX_outputs/ocsort_dance_val'
    dataset_config['TRACKERS_TO_EVAL'] = ['ocsort_dance_val_val']
    dataset_config['TRACKER_SUB_FOLDER'] = ''
    dataset_config['SEQ_INFO'] = {
        'dancetrack0004': 1203,
        'dancetrack0005': 1203,
        'dancetrack0007': 1203,
        'dancetrack0010': 1203,
        'dancetrack0014': 1203,
        'dancetrack0018': 503,
        'dancetrack0019': 2402,
        'dancetrack0025': 803,
        'dancetrack0026': 302,
        'dancetrack0030': 1263,
        'dancetrack0034': 923,
        'dancetrack0035': 703,
        'dancetrack0041': 1003,
        'dancetrack0043': 183,
        'dancetrack0047': 1203,
        'dancetrack0058': 1601,
        'dancetrack0063': 1000,
        'dancetrack0065': 702,
        'dancetrack0073': 703,
        'dancetrack0077': 1203,
        'dancetrack0079': 1202,
        'dancetrack0081': 984,
        'dancetrack0090': 1004,
        'dancetrack0094': 603,
        'dancetrack0097': 1203
    }
    dataset_config['CLASSES_TO_EVAL'] = ['pedestrian']
    dataset_config['BENCHMARK'] = 'DanceTrack'  # 虽然是 MotChallenge，但配置为 DanceTrack
    dataset_config['SPLIT_TO_EVAL'] = 'val'
    dataset_config['INPUT_AS_ZIP'] = False
    dataset_config['DO_PREPROC'] = True
    dataset_config['SKIP_SPLIT_FOL'] = True
    dataset_config['GT_LOC_FORMAT'] = '{gt_folder}/{seq}/gt/gt.txt'  # 匹配你的 GT 路径

    # 创建数据集实例
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    print("Seq list:", dataset.seq_list)

    # 指标列表
    metrics_list = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity()
    ]

    # 创建评估器并运行
    evaluator = trackeval.Evaluator(config)
    evaluator.evaluate([dataset], metrics_list)

if __name__ == '__main__':
    main()