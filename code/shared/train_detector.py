"""Run a recorded GPU experiment, always using validation rather than test data."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback

os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'

import torch
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.utils import SETTINGS


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted run from its own last.pt.')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get('required_preflight'):
        preflight = config['required_preflight']
        audit = json.loads(Path(preflight['audit']).read_text())
        diagnostic = json.loads(Path(preflight['validation_diagnostic']).read_text())
        if audit.get('status') != 'passed' or not audit.get('all_retained_train_val_labels_match_source'):
            raise RuntimeError('Required label audit has not passed.')
        if diagnostic.get('split') != 'val' or diagnostic.get('test_split_used') is not False:
            raise RuntimeError('Required validation-only recognition diagnostic is missing or invalid.')
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('This experiment requires the verified AMD GPU environment.')
    SETTINGS.update({'sync': False})
    torch.set_num_threads(4)
    model_file = Path(config['model'])
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if digest != config['model_sha256']:
        raise RuntimeError('Pretrained checkpoint hash does not match the recorded source.')
    training = config['train']
    if Path(training['data']).name == 'full.yaml':
        data_status = json.loads(Path('/home/ml/data/military-aircraft/full_status.json').read_text())
        if data_status['status'] != 'ready_for_experiments':
            raise RuntimeError('Full dataset quality/leakage checks are not complete.')
    target = Path(training['project']) / training['name']
    if target.exists() and not args.resume:
        raise FileExistsError(f'Run already exists: {target}. Choose a new name to preserve it.')
    resume_options = {}
    completed_before_resume = 0
    if args.resume:
        checkpoint = target / 'weights' / 'last.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        saved_args = dict(saved['train_args'])
        if str(saved_args.get('device')) == str(training['device']):
            saved_args['device'] = training['device']
        completed_before_resume = saved['epoch'] + 1
        with (target / 'results.csv').open() as stream:
            epochs = [int(row['epoch']) for row in csv.DictReader(stream)]
        if (saved.get('optimizer') is None or not 0 < completed_before_resume < training['epochs']
                or epochs != list(range(1, completed_before_resume + 1))
                or any(saved_args.get(key) != value for key, value in training.items())):
            raise RuntimeError('Checkpoint, CSV history, and training configuration must agree before resuming.')
        resume_options = {'resume': str(checkpoint), 'save_dir': str(target)}
        model_file = checkpoint
    started = time.monotonic()
    record = {
        'purpose': config['purpose'], 'status': 'starting',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'hip': torch.version.hip, 'ultralytics': ultralytics_version,
        'python': platform.python_version(), 'configuration': config,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'test_set_used': False,
        'test_set_previously_evaluated': bool(config.get('test_set_previously_evaluated', False)),
    }
    if args.resume:
        record.update(resumed_after_epoch=completed_before_resume, epochs_completed=completed_before_resume,
                      resume_checkpoint_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                      timing_scope='Current process segment. CSV time also restarts on resume.')
    status = Path('/home/ml/project-logs') / (training['name'] + '.json')
    write_json(status, record)
    model = YOLO(str(model_file))
    batches = 0

    def progress(trainer):
        nonlocal batches
        batches += 1
        if batches % 20 == 0:
            record.update(status='training', epoch=trainer.epoch + 1, batches_seen=batches,
                          elapsed_seconds=round(time.monotonic()-started, 2),
                          gpu_allocated_gib=round(torch.cuda.memory_allocated()/1024**3, 2))
            write_json(status, record)
            print(json.dumps({key: record[key] for key in ['status', 'epoch', 'batches_seen', 'elapsed_seconds', 'gpu_allocated_gib']}), flush=True)

    def epoch_done(trainer):
        record.update(status='training', epochs_completed=min(trainer.epoch + 1, training['epochs']),
                      validation_metrics={key: float(value) for key, value in trainer.metrics.items()},
                      elapsed_seconds=round(time.monotonic()-started, 2))
        write_json(status, record)

    model.add_callback('on_train_batch_end', progress)
    model.add_callback('on_fit_epoch_end', epoch_done)
    try:
        model.train(**training, **resume_options)
        with (model.trainer.save_dir / 'results.csv').open() as stream:
            completed_epochs = len(list(csv.DictReader(stream)))
        record.update(status='complete', elapsed_seconds=round(time.monotonic()-started, 2),
                      epochs_completed=completed_epochs,
                      save_dir=str(model.trainer.save_dir),
                      best_checkpoint=str(model.trainer.best), last_checkpoint=str(model.trainer.last),
                      max_gpu_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3, 2),
                      max_gpu_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3, 2))
        write_json(status, record)
        write_json(model.trainer.save_dir / 'experiment_record.json', record)
        print(json.dumps(record, indent=2), flush=True)
    except Exception:
        record.update(status='failed', error=traceback.format_exc(), elapsed_seconds=round(time.monotonic()-started, 2))
        write_json(status, record)
        raise


if __name__ == '__main__':
    main()
