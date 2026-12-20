from fit import *
from collections import Counter
import hashlib

def main():
    seen=set()
    files=[]
    for j,(tr,cal,held) in enumerate(splits()):
        assert len(tr)==24 and len(cal)==6 and len(held)==15 and len(set(tr+cal+held))==45
        assert not seen.intersection(held)
        seen.update(held)
        logs={tag:read(ROOT/f'{j}-{tag}.csv') for tag in KINDS}
        for i in range(9):
            assert len({(logs[k][i]['sum_x'],logs[k][i]['sum_y']) for k in KINDS})==1
            for pair in [('still','motion'),('base','late')]:
                assert len({(logs[k][i]['center'],logs[k][i]['target']) for k in pair})==1
        for tag in KINDS:
            path=ROOT/f'{j}-{tag}.pt'
            assert all(torch.isfinite(v).all() for v in torch.load(path,weights_only=True,map_location='cpu')['weights'].values())
            files.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        z=read(ROOT/f'synth{j}.csv')
        assert len(z)==270*3*len(ALL)
        for tag in ALL:
            for kind in ('isolated','curved'):
                series=[r for r in z if r['model']==tag and r['kind']==kind]
                if tag=='center':
                    assert all(len({(v['tp'],v['pred']) for v in series[k:k+3]})==1 for k in range(0,len(series),3))
    assert seen==set(th.split_names()[0])
    rows=sum([read(ROOT/f'dev{j}.csv') for j in range(3)],[])
    ref=read(th.REF/'development/frames.csv')
    targets={(r['record'],r['frame']):r['points'] for r in ref if 4<=int(r['frame'])<=25}
    assert all(targets[r['record'],r['t']]==r['gt'] for r in rows)
    for r in read(ROOT/'development.csv')[:6]:
        g=[s for s in rows if s['model']==r['model']]
        t,n,y=[sum(int(x[k]) for x in g) for k in ('tp','pred','gt')]
        assert y==2387 and abs(200*t/(y+n)-float(r['f1']))<1e-10
    save('checkpoints',files)
    grid=read(ROOT/'grid_total.csv')
    pairs=read(ROOT/'synthetic.csv')
    dif=[]
    for x in grid:
        if x['case']=='both' and x['p'] in ('0','4','8'):
            r=next(r for r in pairs if r['kind']=='isolated' and r['p']==x['p'] and r['model']==x['model'])
            dif.append(dict(model=r['model'],p=r['p'],original=r['f1'],replay=x['f1'],difference=float(x['f1'])-float(r['f1'])))
    save('replay',dif)
    print('Checks passed. Largest absolute F1 discrepancy',max(abs(r['difference']) for r in dif))
if __name__=='__main__':
    main()
