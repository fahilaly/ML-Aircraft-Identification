"""Run one frozen-checkpoint evaluation on the untouched test split."""
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'

import torch
import yaml
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.utils import SETTINGS


DATA = Path('/home/ml/data/military-aircraft/dataset/full.yaml')
CHECKPOINT = Path('/home/ml/runs/aircraft/improvement_resolution640_seed42/weights/best.pt')
PROJECT = Path('/home/ml/runs/aircraft')
NAME = 'final_test_yolo11n_640_seed42'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def test_coverage(dataset_yaml):
    config = yaml.safe_load(dataset_yaml.read_text())
    names = config['names']
    image_list = Path(config['test'])
    image_paths = [Path(line.strip()) for line in image_list.read_text().splitlines() if line.strip()]
    class_counts = [0] * len(names)
    object_count = 0
    for image in image_paths:
        label = dataset_yaml.parent / 'labels' / 'test' / (image.stem + '.txt')
        if not label.exists():
            continue
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            class_id = int(line.split()[0])
            class_counts[class_id] += 1
            object_count += 1
    return {
        'image_count': len(image_paths),
        'object_count': object_count,
        'class_count_with_objects': sum(count > 0 for count in class_counts),
        'class_count_without_objects': sum(count == 0 for count in class_counts),
        'classes_without_test_objects': [names[i] for i, count in enumerate(class_counts) if count == 0],
        'objects_per_class': {names[i]: count for i, count in enumerate(class_counts)},
    }


def main():
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('This evaluation requires the verified AMD GPU environment.')
    if not CHECKPOINT.is_file() or not DATA.is_file():
        raise FileNotFoundError('The selected checkpoint or prepared dataset YAML is missing.')
    output = PROJECT / NAME
    if output.exists():
        raise FileExistsError(f'Evaluation output already exists: {output}')

    SETTINGS.update({'sync': False})
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(CHECKPOINT))
    started = time.monotonic()
    metrics = model.val(
        data=str(DATA), split='test', imgsz=640, batch=16, workers=4,
        device=0, project=str(PROJECT), name=NAME, exist_ok=False,
        plots=True, save_json=True, verbose=False, conf=0.001, iou=0.7,
        max_det=300,
    )
    record = {
        'status': 'complete',
        'evaluation_only': True,
        'split': 'test',
        'test_set_used_for_training_or_tuning': False,
        'model': 'YOLO11n fine-tuned at 640 pixels for 20 epochs',
        'checkpoint': str(CHECKPOINT),
        'checkpoint_sha256': sha256(CHECKPOINT),
        'selected_by': 'Highest validation mAP50-95 among the three full-data runs before test evaluation.',
        'data_yaml': str(DATA),
        'imgsz': 640,
        'batch': 16,
        'confidence_threshold': 0.001,
        'nms_iou_threshold': 0.7,
        'max_detections_per_image': 300,
        'test_coverage': test_coverage(DATA),
        'metrics': {key: float(value) for key, value in metrics.results_dict.items()},
        'runtime_seconds': round(time.monotonic() - started, 2),
        'peak_allocated_gpu_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__,
        'hip': torch.version.hip,
        'ultralytics': ultralytics_version,
        'python': platform.python_version(),
        'output_directory': str(output),
        'plots_and_coco_predictions': True,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'test_evaluation.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
