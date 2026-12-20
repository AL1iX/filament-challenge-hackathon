from rules import *
from generate import models,scene,B
from collections import Counter
def main():
    nets,_=models([0,5,10])
    seen=set()
    for name,seed,num in [('cal',17301,72),('hold',17302,144)]:
        rows=read(OUT/(name+'.csv'))
        assert len(rows)==num*57
        counts=Counter(r['center'] for r in rows)
        assert len(counts)==num*3 and set(counts.values())=={19}
        assert not seen.intersection(counts)
        seen.update(counts)
        for i in [0,4,8]:
            copy=scene(seed,i,nets)
            for x,y in zip(copy,rows[57*i:57*(i+1)]):
                for k in ('center','peaks','tp','gt','pred'):
                    assert str(x[k])==y[k],(k,i)
        print(name,'replayed',flush=True)
    for name in ('controlled','controlled/confirm'):
        assert not seen.intersection(x['center'] for x in read(OUT.parent/name/'scenes.csv'))
    data=read(OUT/'hold.csv')
    for r in read(OUT/'curves.csv'):
        sub=[x for x in data if x['sigma']==r['sigma'] and float(x['d'])==float(r['d']) and (r['d']=='0' or x['mode']==r['mode'])]
        assert len(sub)==144
        score=200*sum(int(x['tp']) for x in sub)/sum(int(x['pred'])+int(x['gt']) for x in sub)
        assert abs(score-float(r['value']))<1e-8
    target=json.loads((OUT/'targets.json').read_text())
    for r in read(OUT/'policy.csv'):
        if r['ref']!='1':
            continue
        sums=np.zeros(3)
        counts=Counter()
        for i in range(0,len(data),19):
            for m in range(3):
                for start in range(4):
                    opts=[data[i+1+m+3*(start+j)] for j in range(3)]
                    def cost(x):
                        if r['rule']=='image':
                            return abs(float(x['diff'])-target['image'])
                        val=float(x['d'])
                        if r['rule']=='ratio':
                            val/=float(x['width'])
                        return abs(np.log2(val)-np.log2(target[r['rule']]))
                    idx=list(H).index(int(r['rule'])) if r['rule'].isdigit() else int(np.argmin([cost(x) for x in opts]))
                    counts[idx]+=1
                    sums+=[int(opts[idx][k]) for k in ['tp','pred','gt']]
        assert abs(f(sums)-float(r['f1']))<1e-9 and all(counts[j]==int(r['h'+str(h)]) for j,h in enumerate(H))
    print('All checks passed')
if __name__=='__main__':
    main()
