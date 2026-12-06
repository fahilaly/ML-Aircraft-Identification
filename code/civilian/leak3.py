"""Crop-level similarity: archive & dev target crops vs all training crops, in pretrained DINOv2 space. Post-hoc audit, no tuning."""
import glob,numpy as np,torch,train_cls as tc
from PIL import Image,ImageDraw
from common import protocol,load,crop,iou
import json
from pathlib import Path
if __name__=='__main__':
    bb=torch.hub.load(tc.REPO,'dinov2_vitb14',source='local',pretrained=False); bb.load_state_dict(torch.load(tc.WEIGHTS,map_location='cpu')); bb=bb.cuda().eval()
    tf=tc.T.Compose([tc.PadSquare(),tc.T.Resize((224,224)),tc.T.ToTensor(),tc.T.Normalize(tc.MEAN,tc.STD)])
    @torch.inference_mode()
    def emb(ims,flip=False):
        o=[]
        for i in range(0,len(ims),48):
            x=torch.stack([tf(m) for m in ims[i:i+48]]).cuda(); x=x.flip(3) if flip else x
            with torch.autocast('cuda',dtype=torch.float16): f=bb(x).float()
            o.append(torch.nn.functional.normalize(f,dim=1).cpu())
        return torch.cat(o)
    tr=[f for f in glob.glob('data/cls80r/train/*/*.jpg')]; E=emb([Image.open(f).convert('RGB') for f in tr])
    res=json.loads(Path('final_results.json').read_text()); top=[]
    for s,k in(('val','development'),('test','archive_test')):
        it=[]
        for r,P in zip(protocol['splits'][s],res[k]['predictions']):
            im,t=load(r)
            for f,b in t: it.append((crop(im,b),f,any(p['family']==f and iou(p['box'],b)>=.5 for p in P),r['file']))
        ims=[x[0] for x in it]; S=torch.maximum(emb(ims)@E.T,emb(ims,True)@E.T); m,j=S.max(1); m=m.numpy()
        print(s,len(it),'max-sim quantiles',np.quantile(m,[.1,.5,.9,.99]).round(3),{a:int((m>=a).sum()) for a in(.8,.85,.9,.95)})
        for lo,hi in((0,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.1)):
            q=[x[2] for x,v in zip(it,m) if lo<=v<hi]; print('   sim',lo,hi,'n',len(q),'correct',sum(q))
        same=sum(Path(tr[int(a)]).parent.name==x[1] for a,x in zip(j,it)); print('   nearest train crop same family',same)
        if s=='test': top=sorted(zip(m,it,[tr[int(a)] for a in j]),key=lambda z:-z[0])[:20]
        files={x[3] for x in it}; 
    W=Image.new('RGB',(5*330,4*170)); d=ImageDraw.Draw(W)
    for i,(v,x,f) in enumerate(top):
        X,Y=i%5*330,i//5*170
        for n,c in enumerate((x[0].copy(),Image.open(f).convert('RGB'))): c.thumbnail((160,145)); W.paste(c,(X+n*163,Y+18))
        d.text((X,Y+2),f'{v:.2f} {x[1]} | {Path(f).parent.name} {Path(f).name[:6]}',fill='yellow')
    W.save('logs/archive_pairs.png')
