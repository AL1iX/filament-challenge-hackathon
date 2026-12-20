"""Paired pilot inference. No new scenes generated here."""
from detector import BASE,HERE,B,read,save,np,COUNT,CONFIRM
from collections import Counter
import math
from scipy.spatial.distance import cdist

def assess(meta,labels,baseline):
    ref=B/'результаты/reference/development'
    frames=[x for x in read(ref/'frames.csv') if 4<=int(x['frame'])<=25]
    pts=[x for x in read(ref/'points.csv') if 4<=int(x['frame'])<=25]
    names={x['record'] for x in frames}
    assert len(frames)==990 and len(pts)==2387 and len(names)==45
    groups={}
    for x in pts:
        groups.setdefault((x['record'],x['frame']),[]).append((float(x['x']),float(x['y'])))
    near=0
    for p in groups.values():
        d=cdist(p,p)
        np.fill_diagonal(d,np.inf)
        near+=sum(d.min(1)<=6)
    assert near==292
    def med(rows,key):
        return np.median([float(x[key]) for x in rows])
    out=[]
    def add(key,a,b,ok):
        out.append(dict(metric=key,development=a,pilot=b,passed=int(ok)))
    a=len(pts)/990
    b=len(labels)/COUNT
    add('gt_per_frame',a,b,.5*a<=b<=2*a)
    a=100*sum(x['points']=='0' for x in frames)/990
    b=100*sum(x['gt']=='0' for x in meta)/COUNT
    add('empty_percent',a,b,abs(a-b)<=15)
    a=med(pts,'angle_deg')
    b=med(labels,'angle_deg')
    add('angle_deg',a,b,abs(a-b)<=15)
    a=100*near/len(pts)
    b=100*sum(float(x['near'])<=6 for x in labels)/len(labels)
    add('near_percent',a,b,abs(a-b)<=10)
    a=med(read(BASE.parent/'kinematics/optics.csv'),'width')
    b=med(meta,'width')
    add('width',a,b,4.3<=b<=5.9)
    add('base_f1',75.734,baseline,abs(baseline-75.734)<=15)
    save('domain',out)
    print(out)

def main():
    rows=read(HERE/'scores.csv')
    meta=read(HERE/'scenes.csv')
    labels=read(HERE/'labels.csv')
    assert len(meta)==COUNT and len(rows)==COUNT*13
    fields='gt pred tp strict far hitfar keep hitkeep'.split()
    data={}
    for x in rows:
        key=x['mode'],int(x['m']),int(x['h'])
        scene=int(x['scene'])
        data.setdefault(key,np.full((COUNT,len(fields)),-1))[scene]=[int(x[k]) for k in fields]
    assert len(data)==13 and all(np.all(a>=0) for a in data.values())
    assert all(np.array_equal(a[:,0],data['center',0,0][:,0]) for a in data.values())
    rng=np.random.default_rng(1702)
    w=np.zeros((30001,COUNT))
    w[0]=1
    for i in range(9):
        size=COUNT//9
        w[1:,i::9]=rng.multinomial(size,np.full(size,1/size),size=30000)
    def score(a):
        gt,p,tp,strict,far,hitfar,keep,hitkeep=a.T
        return dict(f1=200*tp/(gt+p),strict=200*strict/(gt+p),recall=100*tp/gt,
                    far=100*hitfar/far,keep=100*keep/gt)
    total=[]
    perf={}
    for (mode,m,h),a in data.items():
        v=w@a
        assert np.all(v[:,0]>0) and np.all(v[:,4]>0)
        perf[mode,m,h]=score(v)
        c=a.sum(0)
        total.append(dict(mode=mode,m=m,h=h,gt=c[0],pred=c[1],tp=c[2],fp=c[1]-c[2],fn=c[0]-c[2],
                    both=c[6],tp_both=c[7],**score(c)))
    assess(meta,labels,perf['shared',1,1]['f1'][0])
    contrasts,blocks=[],[]
    def report(mode,key,which,x):
        lo,hi=np.percentile(x[1:],[2.5,97.5])
        se=x[1:].std(ddof=1)
        contrasts.append(dict(mode=mode,metric=key,contrast=which,value=x[0],lo=lo,hi=hi,se=se))
        if which=='interaction' and key=='f1':
            print(contrasts[-1])
            if not CONFIRM and mode=='shared':
                print('planned N',max(180,9*math.ceil(1.2*180*(3.242*se/4)**2/9)))
    for mode in ('shared','independent'):
        for key in ('f1','strict','far','recall','keep'):
            def y(m,h):
                return perf[mode,m,h][key]
            a,b=y(1,1)-y(1,4),y(2,1)-y(2,4)
            report(mode,key,'interaction',b-a)
            for h in (1,2,4):
                report(mode,key,'speed_at_'+str(h),y(1,h)-y(2,h))
            for m in (1,2):
                report(mode,key,'lag_at_'+str(m),y(m,1)-y(m,4))
        for i in range(9):
            def cell(m,h):
                return score(data[mode,m,h][i::9].sum(0))['f1']
            blocks.append(dict(mode=mode,n=meta[i]['n'],snr=meta[i]['snr'],gt=data[mode,1,1][i::9,0].sum(),
                    m1h1=cell(1,1),m1h4=cell(1,4),m2h1=cell(2,1),m2h4=cell(2,4),
                    interaction=cell(2,1)-cell(2,4)-cell(1,1)+cell(1,4)))
    save('summary',total)
    save('effects',contrasts)
    save('blocks',blocks)

if __name__=='__main__':
    main()
