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

    # 数据集配置 (MOT17 val half)
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config['GT_FOLDER'] = r'/mnt/d/OC_SORT/OC_SORT/datasets/mot/train'
    dataset_config['TRACKERS_FOLDER'] = r'/home/myunix/OC_SORT_JITTOR/evaldata/trackers/mot_challenge/MOT17-val'
    dataset_config['TRACKERS_TO_EVAL'] = ['ocsort_mot17_half_results']
    dataset_config['CLASSES_TO_EVAL'] = ['pedestrian']
    dataset_config['BENCHMARK'] = 'MOT17'
    dataset_config['SPLIT_TO_EVAL'] = 'val'
    dataset_config['INPUT_AS_ZIP'] = False
    dataset_config['DO_PREPROC'] = True
    dataset_config['TRACKER_SUB_FOLDER'] = 'data'
    dataset_config['GT_LOC_FORMAT'] = '{gt_folder}/{seq}/gt/gt_val_half.txt'  # 自定义 GT 路径
    dataset_config['SKIP_SPLIT_FOL'] = True

    # 创建 seqmap
    seqmap_path = r'/home/myunix/OC_SORT_JITTOR/datasets/mot/train/seqmaps/MOT17-val-half.txt'
    if not os.path.exists(os.path.dirname(seqmap_path)):
        os.makedirs(os.path.dirname(seqmap_path))
    with open(seqmap_path, 'w') as f:
        f.write('MOT17-02-FRCNN\n')
        f.write('MOT17-04-FRCNN\n')
        f.write('MOT17-05-FRCNN\n')
        f.write('MOT17-09-FRCNN\n')
        f.write('MOT17-10-FRCNN\n')
        f.write('MOT17-11-FRCNN\n')
        f.write('MOT17-13-FRCNN\n')
    dataset_config['SEQMAP_FILE'] = seqmap_path
    dataset_config['SEQ_INFO'] = {
        'MOT17-02-FRCNN': 299,
        'MOT17-04-FRCNN': 837,
        'MOT17-05-FRCNN': 637,
        'MOT17-09-FRCNN': 525,
        'MOT17-10-FRCNN': 654,
        'MOT17-11-FRCNN': 900,
        'MOT17-13-FRCNN': 750
    }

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
