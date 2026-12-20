"""Post hoc transfer and failure checks. Frozen targets."""
from rules import *
from analysis import ci
a=load('hold')
w=np.ones((20001,144))
rng=np.random.default_rng(17303)
for i in range(9):
    w[1:,i::9]=rng.multinomial(16,np.full(16,1/16),size=20000)
target=json.loads((OUT/'targets.json').read_text())['image']
j=choice(a,'image',target)
u=select(a,j)
b=select(a,np.zeros_like(j))
out=[]
for k,s in enumerate(SIG):
    for m in ['all',*MODES]:
        ix=slice(None) if m=='all' else [MODES.index(m)]
        def perf(x):
            return f(w@x[:,ix,k].sum((1,2)))
        q,p=perf(u),perf(b)
        out.append(dict(sigma=s,mode=m,image=q[0],base=p[0],**ci(q-p)))
save('sensitivity',out)
counts=[]
for k,s in enumerate(SIG):
    for i,m in enumerate(MODES):
        for r,d in enumerate(D):
            tp,n,g=a[:,i,k,r,:3].sum(0)
            counts.append(dict(sigma=s,mode=m,d=d,tp=tp,fp=n-tp,fn=g-tp,pred=n))
save('errors',counts)
print('centers cal, hold',load('cal')[:,0,0,0,2].sum(),a[:,0,0,0,2].sum())
