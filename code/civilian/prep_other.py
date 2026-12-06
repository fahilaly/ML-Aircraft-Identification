"""cls80r = cls80 plus an 'other' class: stock-finder boxes on photos with no target family, plus other FGVC types."""
import json, shutil, tarfile, random, numpy as np, torch, dedupe as D
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from common import protocol, load, crop, BASE, RESULT
if __name__=='__main__':
    torch.set_num_threads(6)
    S=Path('data/cls80'); O=Path('data/cls80r')
    for f in S.rglob('*.jpg'):
        q=O/f.relative_to(S); q.parent.mkdir(parents=True,exist_ok=True)
        if not q.exists(): shutil.copy2(f,q)
    for s in('train','val'): (O/s/'other').mkdir(exist_ok=True)
    screen=json.loads((RESULT/'direct_split_screen.json').read_text()); ex={n for _,n in screen['development_training_flags']}
    ex.add(random.Random(42).sample([r for r in protocol['splits']['train'] if r['truth']],8)[1]['file'])
    net=YOLO(str(BASE/'yolo11s.hf.pt'))
    for s in('train','val'):
        for r in protocol['splits'][s]:
            if r['truth'] or (s=='train' and r['file'] in ex): continue
            rgb,_=load(r); b=net.predict(rgb,classes=[4],imgsz=640,conf=.15,iou=.6,max_det=6,device='cpu',verbose=False)[0].boxes
            for i,x in enumerate(b.xyxy.tolist()):
                if min(x[2]-x[0],x[3]-x[1])<16: continue
                c=crop(rgb,x); c.thumbnail((512,512)); c.save(O/s/'other'/f"{Path(r['file']).stem}_{i}.jpg",quality=94)
    with tarfile.open('data/fgvc-annotations.tar.gz') as t:
        box={l.split()[0]:list(map(int,l.split()[1:])) for l in t.extractfile('fgvc-aircraft-2013b/data/images_box.txt').read().decode().splitlines()}
    skip={'.pt','.json','.py','.pyc','.txt','.log','.npy','.pth','.yaml'}
    ph=[h for d in D.PROJECT for p in d.rglob('*') if p.is_file() and p.suffix.lower() not in skip for _,h in [D.dhash((p,False))] if h]
    P=np.unpackbits(np.stack([h[0] for h in ph]),axis=1).astype(bool); n=dup=0
    for f in sorted(Path('data/fgvc_other').glob('*.jpg')):
        h=D.dhash((f,True))[1]
        if h is None or any((np.unpackbits(v).astype(bool)[None]!=P).sum(1).min()<=8 for v in h): dup+=1; continue
        x1,y1,x2,y2=box[f.stem]; c=crop(Image.open(f).convert('RGB'),[x1-1,y1-1,x2,y2]); c.thumbnail((512,512)); c.save(O/'train/other'/f'fgvc_{f.name}',quality=94); n+=1
    print('fgvc other',n,'dups',dup,{s:len(list((O/s/'other').iterdir())) for s in('train','val')})
