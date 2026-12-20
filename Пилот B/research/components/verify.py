from experiment import ROOT,read,models,scene,np,P,L
from collections import Counter
def main():
    seen=set()
    nets,_=models([0,5,10])
    for name,seed,num in [('cal',17401,54),('hold',17402,108)]:
        rows=read(ROOT/(name+'.csv'))
        counts=Counter(r['center'] for r in rows)
        assert Counter(counts.values())==Counter({32:3*num,24:num})
        assert not seen.intersection(counts)
        seen.update(counts)
        assert all(int(x['sites'])>0 for x in rows)
        for i in [0,4,8]:
            repeat=scene(seed,i,nets)
            for x,y in zip(repeat,rows[i*120:(i+1)*120]):
                for k in ('center','peaks','tp','gt','pred','estimate'):
                    assert str(x[k])==y[k],(k,i)
        print(name,'replayed',flush=True)
    for name in ('cal','hold'):
        assert not seen.intersection(r['center'] for r in read(ROOT.parent/'displacement'/(name+'.csv')))
    for r in read(ROOT/'curves.csv'):
        sub=[x for x in rows if x['kind']==r['kind'] and x['sigma']==r['sigma'] and x['P']==r['P'] and (r['L']=='all' or x['L']==r['L'])]
        tp,g,n=[sum(int(x[k]) for x in sub) for k in ['tp','gt','pred']]
        assert abs(200*tp/(g+n)-float(r['value']))<1e-10
    for r in read(ROOT/'thresholds.csv'):
        curve=[float(x['value']) for x in read(ROOT/'curves.csv') if all(x[k]==r[k] for k in ('kind','sigma','L'))]
        p5=next((str(p) for j,p in enumerate(P) if max(curve[j:])<=curve[0]-5),'none')
        assert p5==r['P5']
    print('All checks passed')
if __name__=='__main__':
    main()
