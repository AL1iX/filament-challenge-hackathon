"""Additional evaluation, never used inside extraction."""
from evaluate import HERE,B,read,save,names,match,coord,ci,f1,weights,auc_boot
from collections import defaultdict
import numpy as np


def main():
    grouped,ref = defaultdict(list),defaultdict(list)
    for r in read(HERE/'extra_candidates.csv'):
        grouped[r['record'],int(r['t']),int(r['policy'])].append(r)
    groups = {(r['record'],int(r['t']),int(r['policy']),r['group']):r
              for r in read(HERE/'extra_choices.csv')}
    for r in read(B/'результаты/reference/development/points.csv'):
        ref[r['record'],int(r['frame'])].append(coord(r))
    modes = ['fixed','H8','NCC','weak']
    scores,stats = [],[]
    risks = defaultdict(list)
    for k in (3,2):
        counts = {m:np.zeros((len(names),3),int) for m in modes}
        for i,name in enumerate(names):
            for t in range(4,26):
                points = grouped[name,t,k]
                gt = ref[name,t]
                for mode in modes:
                    selected = [p for p in points if p['lag']==('1' if mode=='fixed'
                                else groups[name,t,k,p['group']][mode])]
                    matches = match(gt,[coord(r) for r in selected],3)
                    tp = len(matches)
                    counts[mode][i] += [tp,len(selected)-tp,len(gt)-tp]
                    if mode=='fixed' and k==3:
                        for h in (2,4):
                            ok = {a for a,b,d in match(gt,[coord(p) for p in points if int(p['lag'])==h],3)}
                            for a,b,d in matches:
                                risks[h].append((i,a not in ok,selected[b]))
        for mode,arr in counts.items():
            value = f1(arr.sum(0))
            boot = f1(weights@arr)
            if mode=='fixed':
                base,baseboot = value,boot
            delta = boot-baseboot
            lo,hi = ci(delta)
            tp,fp,fn = arr.sum(0)
            scores.append(dict(steps=k,mode=mode,tp=tp,fp=fp,fn=fn,f1=value,
                               delta=value-base,low=lo,high=hi))
    for h,rows in risks.items():
        ids = np.array([i for i,y,r in rows])
        lost = np.array([y for i,y,r in rows])
        assert len(lost)==1818
        for kind in ('drop','absolute'):
            for tag in ('NCC','H8','weak'):
                v = np.array([(float(r[tag+'1']) if kind=='drop' else 0)-float(r[tag+str(h)])
                              for i,y,r in rows])
                auc,boot,local = auc_boot(lost,v,ids)
                if tag=='NCC':
                    base,baseboot = auc,boot
                lo,hi = ci(boot)
                dlo,dhi = ci(boot-baseboot)
                stats.append(dict(lag=h,kind=kind,tag=tag,auc=auc,low=lo,high=hi,macro=local.mean(),
                                  delta=auc-base,dlo=dlo,dhi=dhi))
    save('extra_f1',scores)
    save('extra_auc',stats)


if __name__=='__main__':
    main()
