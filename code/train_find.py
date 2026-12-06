"""Single-class military finder (YOLO11s, 960 px) on native Windows GPU. Initialized from the 114-class YOLO11s 100-epoch
weights (backbone/neck transfer; new one-class head). One checkpoint per epoch; resumes from the newest readable one."""
import msvcrt, torch
from pathlib import Path
from ultralytics import YOLO

MIL = Path('D:/ML-UQU/military')
NAME = 'find_s960'

if __name__ == '__main__':
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    W = MIL / 'runs' / NAME / 'weights'
    for p in sorted(W.glob('epoch*.pt'), key=lambda p: -int(p.stem[5:])) if W.exists() else []:
        try:
            if torch.load(p, map_location='cpu', weights_only=False).get('optimizer') is None: continue
            print('RESUMING', p, flush=True); YOLO(str(p)).train(resume=True); break
        except (RuntimeError, EOFError, OSError) as e:
            if 'zip' not in str(e) and not isinstance(e, EOFError): raise
            print('unreadable', p, flush=True)
    else:
        YOLO(str(MIL / 'runs/development_yolo11s_long100_640_seed42/weights/best.pt')).train(
            data=str(MIL / 'find/data.yaml'), imgsz=960, epochs=12, patience=5, batch=8, device=0, workers=6,
            optimizer='AdamW', lr0=2e-4, lrf=.05, warmup_epochs=1, warmup_bias_lr=2e-4, cos_lr=True, close_mosaic=3, amp=False,
            seed=42, save_period=1, project=str(MIL / 'runs'), name=NAME, exist_ok=True, plots=True, single_cls=True)
    print('TRAINING_COMPLETE', flush=True)
