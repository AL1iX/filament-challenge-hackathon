from audit import ROOT,f,np,seeds,OLD
from scipy.stats import rankdata
from itertools import product

read=lambda name:f.read(ROOT/(name+'.csv'))
a=read('maxima')
assert len(a)==2*12*180
for r in read('auc'):
    if r['tag']=='delta':
        continue
    values=[]
    for j,s in product([1,2],seeds):
        v=[x for x in a if x['source']==r['source'] and x['tag']==r['tag'] and int(x['fold'])==j and int(x['init'])==s]
        assert len(v)==180
        ranks=rankdata([float(x[k]) for k in ['pos',r['negative']] for x in v])
        values.append((ranks[:180].sum()-180*181/2)/(180**2))
    assert abs(np.mean(values)-float(r['auc']))<1e-10
for r in read('presence'):
    for tag in ['still','motion']:
        n=sum(1 for x in a if x['tag']==tag and x['source']==r['source'] and 1/(1+np.exp(-float(x[r['group']])))>=[0,.70,.65][int(x['fold'])])
        assert n==int(r[tag])
        if r['source']=='normal':
            k='normal' if r['group']=='pos' else r['group']
            z=next(t for t in read('counts') if t['case']=='mp' and t['source']==k)
            assert int(z[tag+'_positive'])==n
for r in read('mix'):
    t=next(x for x in read('counts') if x['source']=='normal' and x['case']==r['case'])
    u=next(x for x in read('counts') if x['source']==r['negative'] and x['case']==r['case'])
    for tag in ['still','motion']:
        tp=int(t[tag+'_tp'])
        assert np.isclose(200*tp/(1080+tp+int(t[tag+'_fp'])+int(u[tag+'_fp'])),float(r[tag+'_f1']))
for r in read('checks'):
    if r['metric']=='D':
        trials=[v for v in f.read(OLD/'trials.csv') if v['mode']==r['source'] and int(v['fold'])>0]
        assert len(trials)==6 and sum(int(v['reversed']) for v in trials)==int(r['reversed'])
print('Verified all AUC by ranks, threshold counts, mixture F1, original reversal counts.')
