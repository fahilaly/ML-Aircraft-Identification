import pickle,numpy as np
from collections import Counter
from common import counts,iou,NAMES
T,D,P=pickle.load(open('dev_cache_v4.pkl','rb'))
V4='cls_vitb336_v4aug';V2,V3='cls_vitb336_v2','cls_vitb336_v3other'; cl=P[V3]; oi=cl.index('other'); idx=[cl.index(c) for c in P[V2]]
def emb(p):
    o=np.zeros((len(p),len(cl)));o[:,idx]=p;return o
def comb(ws,sz,):
    out=[]
    for k in range(len(T)):
        if P[V3,336,.06,sz][k] is None: out.append(None);continue
        s=0
        for (m,size,mg),w in ws.items():
            p=P[m,size,mg,sz][k]
            if m==V2: # v2 has no reject class: give it v3's reject mass
                r=P[V3,336,.06,sz][k][:,[oi]]; p=emb(p)*(1-r); p[:,[oi]]=r
            s=s+w*p
        out.append(s/sum(ws.values()))
    return out
C={'v3':{(V3,336,.06):1},'v4':{(V4,336,.06):1},'v3+v4':{(V3,336,.06):1,(V4,336,.06):1},'v3+v4 3marg':{(m,336,g):1 for m in(V3,V4) for g in(0,.06,.15)},'v4 3marg':{(V4,336,g):1 for g in(0,.06,.15)},'v2+v3+v4 3marg':{(m,336,g):1 for m in(V2,V3,V4) for g in(0,.06,.15)}}
def preds(p,d,c,o=.0):
    R=[]
    for k in range(len(T)):
        L=[]
        if p[k] is not None:
            for b,s,q in zip(*D[960][k],p[k]):
                j=int(q.argmax())
                if s>=d and j!=oi and q[j]>=c:L.append(dict(box=b,score=s*q[j],family=cl[j],det=s))
        R.append(L)
    return R
for n,w in C.items():
    g=comb(w,'gt'); y=[(cl.index(f),q) for t,p in zip(T,g) if p is not None for (f,_),q in zip(t,p)]
    top=sum(int(q.argmax())==a for a,q in y); no=sum(int(np.where(np.arange(len(q))==oi,-1,q).argmax())==a for a,q in y)
    p=comb(w,960); rows=[]
    for d in(.03,.05,.1,.15,.25,.4):
        for c in(0,.2,.3,.35,.4,.45,.5,.6):
            s=sum(counts(t,x) for t,x in zip(T,preds(p,d,c))); rows.append((int(s[0]),int(s[2]),d,c))
    print(n,'GT',top,'GT ignoring other',no,'|',[max((r for r in rows if r[0]/r[1]>=f),default=None) for f in(0,.7,.8,.85)])
p=comb(C['v3+v4 3marg'],960); R=preds(p,.15,.3); E=Counter(); fam=Counter();ok=Counter()
for k,(t,L) in enumerate(zip(T,R)):
    for f,b in t:
        fam[f]+=1
        h=[x for x in L if iou(x['box'],b)>=.5]
        if any(x['family']==f for x in h): ok[f]+=1;continue
        bx=[(s,q) for B,s,q in zip(*D[960][k],p[k]) if iou(B,b)>=.5] if p[k] is not None else []
        if h: E[f,'as',h[0]['family']]+=1
        elif not bx: E[f,'nobox',str(round(max([iou(B,b) for B in D[960][k][0]],default=0),1))]+=1
        elif max(s for s,_ in bx)<.15: E[f,'lowdet','']+=1
        else: E[f,'rejected' if max(bx,key=lambda z:z[0])[1].argmax()==oi else 'lowcls','']+=1
print({f:f'{ok[f]}/{fam[f]}' for f in NAMES}); print(Counter((a[1]) for a in E.elements())); print(E.most_common(45))
