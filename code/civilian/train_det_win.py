"""Single-class finder on native Windows GPU. One checkpoint file per epoch; resumes from newest readable one."""
import msvcrt, torch
from pathlib import Path
from ultralytics import YOLO
if __name__ == '__main__':
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    W = Path('D:/ML-UQU/gpu80/runs/det_s960_v2/weights')
    for p in sorted(W.glob('epoch*.pt'), key=lambda p: -int(p.stem[5:])):
        try:
            if torch.load(p, map_location='cpu', weights_only=False).get('optimizer') is None: continue
            print('RESUMING', p, flush=True); YOLO(str(p)).train(resume=True); break
        except (RuntimeError, EOFError, OSError) as e:
            if 'zip' not in str(e) and not isinstance(e, EOFError): raise
            print('unreadable', p, flush=True)
    else:
        YOLO('D:/ML-UQU/amd/family-finish-cpu/yolo11s.hf.pt').train(data='D:/ML-UQU/gpu80/data/det80/data.yaml', imgsz=960, epochs=20, patience=6,
            batch=8, device=0, workers=6, optimizer='AdamW', lr0=2e-4, lrf=.05, warmup_epochs=1, warmup_bias_lr=2e-4, cos_lr=True, close_mosaic=4, amp=False,
            seed=42, save_period=1, project='D:/ML-UQU/gpu80/runs', name='det_s960_v2', exist_ok=True, plots=False)
    print('TRAINING_COMPLETE', flush=True)
