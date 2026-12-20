"""Only calibration scenes. Freeze targets before reading hold.csv."""
from generate import OUT,read,save,np,MODES,SIG,D,json,digest
H=np.array([1,2,4])
IDS=np.arange(1,5)[:,None]+np.arange(3)[None,:]
def f(a):
    return 200*a[...,0]/np.maximum(1,a[...,1]+a[...,2])

def load(name):
    rows=read(OUT/(name+'.csv'))
    n=len(rows)//57
    assert n==dict(cal=72,hold=144)[name]
    a=np.full((n,3,3,7,6),np.nan)
    for x in rows:
        i=int(x['scene'])
        j=MODES.index(x['mode'])
        k=SIG.index(float(x['sigma']))
        l=D.index(float(x['d']))
        a[i,j,k,l]=[float(x[c]) for c in ('tp','pred','gt','diff','width','move')]
    a[:,1:,:,0]=a[:,:1,:,0]
    assert np.isfinite(a).all() and (a[...,2]==a[:,0,0,0,2,None,None,None]).all()
    return a

def choice(a,rule,t):
    b=a[:,:,:,IDS,:]
    if rule=='image':
        cost=abs(b[...,3]-t)
    else:
        path=np.array(D)[IDS]/(b[...,4] if rule=='ratio' else np.ones_like(b[...,4]))
        cost=abs(np.log2(path)-np.log2(t))
    return np.argmin(cost,axis=-1)

def select(a,j):
    b=a[:,:,:,IDS,:3]
    return np.take_along_axis(b,j[...,None,None],axis=-2)[...,0,:]

def main():
    a=load('cal')
    config={}
    table=[]
    for rule,grid in [('px',.625*2**(np.arange(41)/8)),('ratio',.125*2**(np.arange(41)/8)),('image',np.arange(101)/100)]:
        scores=[]
        for t in grid:
            j=choice(a,rule,t)
            score=f(select(a,j).reshape(-1,3).sum(0))
            scores.append(score)
            table.append(dict(rule=rule,target=t,f1=score))
        config[rule]=float(grid[np.argmax(scores)])
    config['fixed']=int(H[np.argmax(f(a[:,:,:,IDS,:3].sum((0,1,2,3))))])
    config['plan']=digest((OUT/'PLAN.md').read_bytes())
    config['cal']=digest((OUT/'cal.csv').read_bytes())
    config['code']=digest((OUT/'rules.py').read_bytes())
    print(config)
    save('calibration',table)
    path=OUT/'targets.json'
    if path.exists():
        assert json.loads(path.read_text())==config
    else:
        path.write_text(json.dumps(config,indent=2))
if __name__=='__main__':
    main()
