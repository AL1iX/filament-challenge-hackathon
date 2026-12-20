from train17 import *
from collections import defaultdict
def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

w=np.ones((20001,180))
rng=np.random.default_rng(17501)
for j in range(3):
    w[1:,j::3]=rng.multinomial(60,np.full(60,1/60),size=20000)

def interval(a,alpha=5):
    lo,hi=np.percentile(a[1:],[alpha/2,100-alpha/2])
    return dict(value=a[0],lo=lo,hi=hi)
def main():
    rows=read('repeat')
    if (HERE/'other.csv').exists():
        rows+=read('other')
        for s in SEEDS:
            checks=[[(r['sum_x'],r['sum_y']) for r in read('log-'+k+'-'+str(s))] for k in ARCH]
            assert checks[0]==checks[1]==checks[2]
    hashes=defaultdict(set)
    data=defaultdict(list)
    for r in rows:
        hashes[int(r['scene'])].add(r['center'])
        data[r['model'],r['case'],int(r['p'])].append([int(r['scene']),int(r['tp']),int(r['fp']),float(r['score'])])
    assert len(set.union(*hashes.values()))==180 and all(len(x)==1 for x in hashes.values())
    perf={}
    curves=[]
    phases=[]
    for (model,case,p),v in data.items():
        a=np.array(sorted(v))
        assert np.array_equal(a[:,0],np.arange(len(a)))
        tp,fp,response=a[:,1:].sum(0)
        if case.startswith('phase'):
            assert len(a)==36
            phases.append(dict(p=int(case[5:]),dx=p//4,dy=p%4,f1=200*tp/(36+tp+fp),score=response/36))
            continue
        assert len(a)==180
        curves.append(dict(model=model,case=case,p=p,tp=int(tp),fp=int(fp),f1=200*tp/(180+tp+fp),score=response/180))
        if case in ['inner4','inner8','blank']:
            continue
        if p in [0,4,8,12]:
            t,b,r=(w@a[:,1:]).T
            perf[model,case,p]=[200*t/(180+t+b),r/180]
    effects=[]
    for m,c in sorted(set(k[:2] for k in perf)):
        for i,k in enumerate(['F1','peak']):
            for d in [0,8,12]:
                v=perf[m,c,d][i]-perf[m,c,4][i]
                level=2.5 if k=='F1' and m=='repeat' and c=='both' and d!=12 else 5
                effects.append(dict(model=m,case=c,metric=k,d=d,level=100-level,**interval(v,level)))
    if (HERE/'other.csv').exists():
        for seed in SEEDS:
            models=[k+'-'+str(seed) for k in ARCH]
            for i,k in enumerate(['F1','peak']):
                def rec(m):
                    return perf[m,'both',8][i]-perf[m,'both',4][i]
                effects.append(dict(model='dilated-flat-'+str(seed),case='both',metric=k,d=8,level=95,
                          **interval(rec(models[1])-rec(models[0]))))
    patches=read('branches')
    branch=[]
    for tag in ['code0','code1','code2','code4','code7','high','half','deep']:
        v=np.array([float(r[tag]) for r in patches])
        branch.append(dict(metric=tag,**interval(w@v/180)))
    save('decomposition',branch)
    save('curves',curves)
    save('effects',effects)
    save('phases',phases)
    for p in (0,4,8):
        for k in ('f1','score'):
            z=[r[k] for r in phases if r['p']==p]
            print(p,k,min(z),max(z))
    for k in sorted(set((r['model'],r['case']) for r in curves)):
        group=sorted([r for r in curves if (r['model'],r['case'])==k],key=lambda r:r['p'])
        print(*k,' '.join(f"{r['p']}:{r['f1']:.1f}/{r['score']:.3f}" for r in group))
if __name__=='__main__':
    main()
