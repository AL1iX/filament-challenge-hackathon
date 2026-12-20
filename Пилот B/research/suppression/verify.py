from summarize import *
import xml.etree.ElementTree as ET
def main():
    rows=read('other')+read('repeat')
    assert len(rows)==180*(60+40+11)+36*48
    for v in read('curves'):
        group=[r for r in rows if all(r[k]==v[k] for k in ('model','case','p'))]
        tp=sum(int(r['tp']) for r in group)
        fp=sum(int(r['fp']) for r in group)
        assert len(group)==180 and abs(float(v['f1'])-200*tp/(180+tp+fp))<1e-10
    for v in read('decomposition'):
        assert float(v['lo'])<=float(v['value'])<=float(v['hi'])
    for s in SEEDS:
        for kind in ARCH:
            state=torch.load(HERE/f'{kind}-{s}.pt',map_location='cpu',weights_only=True)
            assert all(torch.isfinite(v).all() for v in state['weights'].values())
    old={(r['i'],r['p']):r for r in csv.DictReader((HERE.parent/'components/audit.csv').open()) if float(r['q'])==.47}
    for r in read('recheck'):
        if r['model']=='repeat':
            ref=old[r['scene'],r['p']]
            if (r['tp'],r['n'])!=(ref['tp'],ref['n']):
                print(r,ref)
    ET.parse(HERE/'response.svg')
    print(len(rows),'windows checked')
if __name__=='__main__':
    main()
