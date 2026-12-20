"""Additional descriptive transfer to previously examined 17.4 scenes."""
from pairs import *
def main():
    ref={(int(r['i']),int(r['p'])):r for r in csv.DictReader((HERE.parent/'components/audit.csv').open())
         if float(r['q'])==.47}
    nets={}
    for kind in ARCH:
        for seed in SEEDS:
            tag=f'{kind}-{seed}'
            state=torch.load(HERE/(tag+'.pt'),map_location='cpu',weights_only=True)
            m=net(kind)
            m.load_state_dict(state['weights'])
            nets[tag]=([m.eval()],state['summary']['threshold'])
    nets['repeat']=(models([0,5,10])[0],.47)
    gen.N=gen.pilot.N=256
    rows=[]
    for i in range(108):
        n=(12,18,24)[i%3]
        snr=(8,16,26)[i//3%3]
        geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([17402,i]).spawn(4)]
        lines=gen.pilot.paths(geo,n)
        zero=gen.pilot.axes(lines,0)
        t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in zero.values()])
        t/=np.linalg.norm(t,axis=1)[:,None]
        norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(n,1))
        frame={k:z[len(z)//2]+(np.arange(len(z))-len(z)//2)[:,None]*t[k] for k,z in zero.items()}
        g=np.array([(r['x'],r['y']) for r in gen.pilot.truth(frame)]).reshape(-1,2)
        bg=180+gaussian_filter(back.normal(0,1,(256,256)).astype('f'),12)*360
        eps=noise.standard_normal((3,256,256),dtype='f')
        def view(offset,ch):
            y=gaussian_filter(gen.raster(lines,{k:z+offset*norm[k] for k,z in frame.items()}),2)[16:-16,16:-16]
            return gen.pilot.shot(y*(snr*10*np.sqrt(2*np.pi)*2),bg,eps[ch])
        center=view(0,1)
        raw=np.stack([[view(-p,0),center,view(p,2)] for p in (0,4,8)])
        x=normalize(raw.reshape(-1,256,256)).reshape(raw.shape)
        for tag,(group,cut) in nets.items():
            for p,pred in zip([0,4,8],peaks(maps(group,x),cut,1)):
                tp=len(th.match(g,pred[:,:2],3))
                rows.append(dict(scene=i,model=tag,p=p,tp=tp,n=len(pred),g=len(g)))
        if (i+1)%36==0:
            print(i+1,flush=True)
    save('recheck',rows)
    print('repeat discrepancies',sum((r['tp'],r['n'])!=(int(ref[r['scene'],r['p']]['tp']),int(ref[r['scene'],r['p']]['n'])) for r in rows if r['model']=='repeat'))
    out=[]
    for tag in nets:
        for p in [0,4,8]:
            v=[r for r in rows if r['model']==tag and r['p']==p]
            t,n,g=[sum(r[k] for r in v) for k in ['tp','n','g']]
            assert g==213
            out.append(dict(model=tag,p=p,tp=t,n=n,f1=200*t/(n+g)))
    save('recheck_total',out)
    print([(r['model'],round(r['f1'],1)) for r in out])
if __name__=='__main__':
    main()
