"""Development-only end-to-end score: stock COCO finder + new classifier. Never reads archive or pilot."""
import json, numpy as np, torch
from collections import Counter
from pathlib import Path
from ultralytics import YOLO
import train_cls as tc
from common import protocol, load, crop, iou, counts, RESULT, BASE, NAMES
if __name__=='__main__':
    old=json.loads((RESULT/'development_predictions.json').read_text())
    for cut in (0,.3,.5,.7,.9):
        t=sum(counts(r['truth'],[dict(box=p['box'],family=p['residual'],score=p['detector_score']) for p in r['boxes'] if p['support']>=cut]) for r in old)
        print('OLD support>=',cut,t.tolist())
    ck=torch.load('runs/cls_vitb336_v2/best.pt',map_location='cpu',weights_only=False); cl=ck['classes']; print('classifier epoch',ck['epoch'])
    tf=tc.T.Compose([tc.PadSquare(),tc.T.Resize((ck['size'],)*2),tc.T.ToTensor(),tc.T.Normalize(tc.MEAN,tc.STD)])
    net=tc.Net(len(cl)); net.load_state_dict(ck['state']); net=net.cuda().eval(); det=YOLO(str(BASE/'yolo11s.hf.pt'))
    data=[load(r) for r in protocol['splits']['val']]
    @torch.inference_mode()
    def classify(rgb,boxes):
        out=[]
        for i in range(0,len(boxes),16):
            x=torch.stack([tf(crop(rgb,b)) for b in boxes[i:i+16]]).cuda()
            with torch.autocast('cuda',dtype=torch.float16): p=net(x).float().softmax(1)+net(x.flip(3)).float().softmax(1)
            out.append((p/2).cpu())
        return torch.cat(out)
    ok=tot=0
    for rgb,t in data:
        if t:
            p=classify(rgb,[b for _,b in t]).argmax(1).tolist(); tot+=len(t); ok+=sum(cl[i]==f for i,(f,_) in zip(p,t))
    print('GT-box naming',ok,tot)
    report={}
    for sz in (640,1280):
        preds=[]
        for rgb,t in data:
            b=det.predict(rgb,classes=[4],imgsz=sz,conf=.05,iou=.6,max_det=50,device=0,verbose=False)[0].boxes
            bx=b.xyxy.tolist(); pr=[]
            if bx:
                c,j=classify(rgb,bx).max(1)
                pr=[dict(box=a,det=float(d),cls=float(q),family=cl[int(k)]) for a,d,q,k in zip(bx,b.conf,c,j)]
            preds.append(pr)
        rows=[]
        for d in (.05,.1,.15,.25,.4):
            for c in (0,.3,.4,.5,.6,.7,.8):
                s=l=0
                for (_,t),pr in zip(data,preds):
                    k=[dict(p,score=p['det']*p['cls']) for p in pr if p['det']>=d and p['cls']>=c]
                    s=s+counts(t,k); l=l+counts(t,k,label=False)
                rows.append(dict(det=d,cls=c,correct=int(s[0]),annotated=int(s[1]),emitted=int(s[2]),located=int(l[0]),precision=round(float(s[0]/s[2]),3)))
        report[sz]=rows
        print('== imgsz',sz)
        for r in [r for r in rows if r['cls']==0]: print(r)
        for floor in (.5,.613,.7,.8):
            f=[r for r in rows if r['precision']>=floor]
            print('best at precision >=',floor,max(f,key=lambda r:r['correct']) if f else None)
        e=Counter(); neg=sum(len([p for p in pr if p['det']>=.25]) for (_,t),pr in zip(data,preds) if not t)
        small=Counter()
        for (rgb,t),pr in zip(data,preds):
            for f,b in t:
                h=[p for p in pr if p['det']>=.05 and iou(p['box'],b)>=.5]
                if not h: e[(f,'MISSED')]+=1; small['near' if any(iou(p['box'],b)>=.3 for p in pr) else 'none']+=1
                elif not any(p['family']==f for p in h): e[(f,h[0]['family'])]+=1
        print('boxes>=.25 on photos without a target',neg,'| missed with box at IoU .3-.5 vs none',dict(small)); print('errors',e.most_common(14))
    Path('eval_dev_v2.json').write_text(json.dumps(report,indent=1))
