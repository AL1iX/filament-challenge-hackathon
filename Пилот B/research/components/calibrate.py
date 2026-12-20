"""Loss curves and a brightness baseline estimated on calibration data only."""
from experiment import ROOT,L,P,SIG,np,read,json,digest,save
def data(name,kind='straight'):
    rows=[r for r in read(ROOT/(name+'.csv')) if r['kind']==kind]
    sig,lon=(SIG,L) if kind=='straight' else ((2.,),(0,4,8))
    out=np.full((54 if name=='cal' else 108,len(sig),len(lon),len(P),6),np.nan)
    for r in rows:
        a=(int(r['scene']),sig.index(float(r['sigma'])),lon.index(int(r['L'])),P.index(int(r['P'])))
        out[a]=[float(r[k]) for k in ('tp','pred','gt','estimate','diff','width')]
    assert np.isfinite(out).all()
    assert np.all(out[...,2]==out[:,0,0,0,2,None,None,None])
    return out

def f(a):
    return 200*a[...,0]/(a[...,1]+a[...,2])

def main():
    a=data('cal')
    # Median image dissimilarity per P pooled across nuisance factors.
    means=np.median(a[...,4],axis=(0,1,2))
    order=means.argsort()
    table=f(a[:,1,:,:,:3].sum((0,1)))
    cfg=dict(bright=means[order].tolist(),px=np.array(P)[order].tolist(),
             width=float(np.median(a[:,1,0,0,5])),loss=(table[0]-table).tolist(),
             hashes={k:digest((ROOT/k).read_bytes()) for k in ('PLAN.md','cal.csv','experiment.py','profiles.py','calibrate.py')})
    print(cfg['width'],cfg['bright'],cfg['loss'])
    path=ROOT/'calibration.json'
    if path.exists():
        assert json.loads(path.read_text())==cfg
    else:
        path.write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    main()
