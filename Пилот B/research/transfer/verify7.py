from dose import *
import hashlib
rows=[]
for j,(tr,cal,held) in enumerate(folds):
    assert len(set(tr+cal+held))==45 and [len(tr),len(cal),len(held)]==[24,6,15]
    for tag in TAGS:
        root=OUT if tag in NEW else OLD
        path=root/f'{j}-{tag}.pt'
        logs=f.read(path.with_suffix('.csv'))
        assert [int(r['step']) for r in logs]==list(range(100,901,100))
        assert all(np.isfinite(float(r['loss'])) for r in logs)
        if tag in ('mix2','mix4','still'):
            for r,s in zip(logs,f.read(OLD/f'{j}-motion.csv')):
                assert all(abs(float(r[k])-float(s[k]))<0.1 for k in ['center','target'])
        rows.append(dict(fold=j,model=tag,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    limits=f.read(OUT/f'budget_cal{j}.csv')
    for r in limits:
        assert all(float(r[k])<=float(limits[0][k]) for k in ['fp','blank'])
    orig={(r['model'],r['scene'],r['case']):r for r in f.read(OUT/f'pair{j}.csv')}
    for r in f.read(OUT/f'budget_pairs{j}.csv'):
        ref=orig[r['model'],r['scene'],r['case']]
        assert r['digest']==ref['digest']
        if r['cut']==ref['cut']:
            assert r==ref
assert len(set(s for tr,cal,held in folds for s in held))==45
assert len(set(r['sha256'] for r in rows))==21
for file in ['dev_summary','pair_summary','dense_summary','budget_summary']:
    for r in f.read(OUT/(file+'.csv')):
        if 'tp' in r:
            t,p,g=[float(r[k]) for k in ['tp','fp','gt']]
            assert abs(float(r['f1'])-200*t/(t+p+g))<1e-8
        assert np.isfinite(float(r['f1']))
f.save('weights',rows)
print('OK',len(rows))
