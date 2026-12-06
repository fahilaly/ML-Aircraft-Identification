"""Frozen pipeline. Runs dev reproduction first; archive/pilot only if it reproduces; refuses a second run."""
import json,hashlib,sys,numpy as np,torch
from pathlib import Path
from collections import Counter
from PIL import Image,ImageOps
from ultralytics import YOLO
import train_cls as tc
from common import protocol,load,crop,counts,iou,RESULT,NAMES
CFG=dict(finder='runs/det_s960_v2/weights/best.pt',imgsz=960,nms_iou=.6,max_det=50,classifiers=['runs/cls_vitb336_v3other/best.pt','runs/cls_vitb336_v4aug/final.pt'],margins=[0,.06,.15],hflip=True,size=336,det_min=.15,cls_min=0.0,reject='other',
 selection='most correct on development at precision>=0.80 among six variants in ana_v4.py, three-model variant dropped as +2 only')
if __name__=='__main__':
    if Path('final_results.json').exists(): sys.exit('already scored')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    CFG['sha256']={p:sha(p) for p in [CFG['finder'],*CFG['classifiers']]}
    Path('final_config.json').write_text(json.dumps(CFG,indent=1))
    det=YOLO(CFG['finder']); nets=[]
    for c in CFG['classifiers']:
        k=torch.load(c,map_location='cpu',weights_only=False); cl=k['classes']; n=tc.Net(len(cl)); n.load_state_dict(k['state']); nets.append(n.cuda().eval())
    tf=tc.T.Compose([tc.PadSquare(),tc.T.Resize((336,336)),tc.T.ToTensor(),tc.T.Normalize(tc.MEAN,tc.STD)])
    @torch.inference_mode()
    def predict(rgb):
        b=det.predict(rgb,imgsz=960,conf=.03,iou=.6,max_det=50,device=0,verbose=False)[0].boxes
        z=[(x,s) for x,s in zip(b.xyxy.tolist(),b.conf.tolist()) if s>=CFG['det_min']]
        if not z: return []
        tot=0
        for m in CFG['margins']:
            for i0 in [0]:
                q=[]
                for i in range(0,len(z),12):
                    x=torch.stack([tf(crop(rgb,bx,m)) for bx,_ in z[i:i+12]]).cuda()
                    with torch.autocast('cuda',dtype=torch.float16): q.append(sum((n(x).float().softmax(1)+n(x.flip(3)).float().softmax(1))/2 for n in nets).cpu())
                tot=tot+torch.cat(q).numpy()
        tot=tot/(len(nets)*len(CFG['margins'])); o=[]
        for (bx,s),q in zip(z,tot):
            j=int(q.argmax())
            if cl[j]!='other' and q[j]>=CFG['cls_min']: o.append(dict(box=bx,score=float(s*q[j]),family=cl[j]))
        return o
    def run(data):
        per=[(t,predict(r)) for r,t in data]; c=sum(counts(t,p) for t,p in per); l=sum(counts(t,p,label=False) for t,p in per)
        A=np.array([counts(t,p) for t,p in per]); rng=np.random.default_rng(0); B=A[rng.integers(0,len(A),(5000,len(A)))].sum(1)
        ok=Counter();n=Counter()
        for t,p in per:
            for f in NAMES:
                a=counts([x for x in t if x[0]==f],[x for x in p if x['family']==f]); ok[f]+=int(a[0]); n[f]+=int(a[1])
        return dict(photos=len(per),correct=int(c[0]),annotated=int(c[1]),emitted=int(c[2]),located=int(l[0]),recall=c[0]/c[1],precision=c[0]/c[2],recall_ci95=np.percentile(B[:,0]/B[:,1],[2.5,97.5]).tolist(),per_family={f:f'{ok[f]}/{n[f]}' for f in NAMES},predictions=[p for _,p in per])
    show=lambda n,r:print(n,{k:v for k,v in r.items() if k!='predictions'},flush=True)
    R={'development':run([load(r) for r in protocol['splits']['val']])}; show('dev',R['development'])
    d=R['development']
    if (abs(d['correct']-298)>1 or abs(d['emitted']-368)>2): sys.exit('DEV NOT REPRODUCED, archive untouched')
    R['archive_test']=run([load(r) for r in protocol['splits']['test']]); show('archive',R['archive_test'])
    F=[]
    for r in json.loads((RESULT/'direct_fresh_manifest.json').read_text()):
        with Image.open(r['file']) as im: F.append((ImageOps.exif_transpose(im).convert('RGB'),r['truth']))
    R['fresh_pilot']=run(F); show('pilot',R['fresh_pilot'])
    Path('final_results.json').write_text(json.dumps(R,indent=1))
