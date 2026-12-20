"""Descriptive follow-up after the primary analysis. No new fits or tuning."""
from evaluate import *

@torch.inference_mode()
def main():
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    rows=[]
    for j,(_,_,held) in enumerate(splits()):
        nets=networks(j)
        cut={r['model']:float(r['threshold']) for r in read(ROOT/f'cuts{j}.csv')}
        for name in held:
            stack=normalize(th.read_raw(th.DATA,name))
            x=np.stack([stack[t-1:t+2] for t in range(4,26)])
            repeated=np.repeat(x[:,1:2],3,axis=1)
            for mode,windows in [('actual',x),('repeated',repeated)]:
                for tag,heat in infer(nets,windows).items():
                    if tag=='center' or (tag=='gate' and mode=='repeated'):
                        continue
                    candidates=peaks(heat,.1,1)
                    for rule,threshold in [('cal',cut[tag]),('base',cut['base'])]:
                        tp=n=g=empty=0
                        for t,ps in enumerate(candidates,4):
                            pred=ps[ps[:,2]>=threshold,:2]
                            z=truth[name,t]
                            tp+=len(match(z,pred,3))
                            n+=len(pred)
                            g+=len(z)
                            if not z:
                                empty+=len(pred)
                        rows.append(dict(fold=j,record=name,model=tag,mode=mode,rule=rule,tp=tp,pred=n,gt=g,empty_fp=empty))
        print('fold',j,flush=True)
    save('diagnostic_records',rows)
    summary=[]
    for tag in KINDS+['gate']:
        for rule in ['cal','base']:
            for mode in ['actual','repeated']:
                sub=[r for r in rows if (r['model'],r['rule'],r['mode'])==(tag,rule,mode)]
                if not sub:
                    continue
                tp,n,g,e=[sum(r[k] for r in sub) for k in ('tp','pred','gt','empty_fp')]
                assert len(sub)==45 and g==2387
                f1=200*tp/(n+g)
                summary.append(dict(model=tag,mode=mode,rule=rule,tp=tp,fp=n-tp,blank_fp=e,f1=f1))
                if mode=='actual' and rule=='cal':
                    ref=next(r for r in read(ROOT/'development.csv') if r['group']=='all' and r['model']==tag)
                    assert abs(f1-float(ref['f1']))<1e-8
    save('diagnostic_summary',summary)
if __name__=='__main__':
    main()
