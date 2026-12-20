from fit import *
from collections import defaultdict
from scipy.spatial.distance import cdist
sys.path.insert(0,str(ROOT.parent/'suppression'))
from pairs import source
from metrics import match

def networks(fold):
    models={}
    for tag in KINDS:
        s=torch.load(ROOT/f'{fold}-{tag}.pt',map_location='cpu',weights_only=True)
        assert s['fold']==fold and s['kind']==tag
        m=net(tag)
        m.load_state_dict(s['weights'])
        models[tag]=m.eval()
    return models

@torch.inference_mode()
def infer(nets,a):
    parts=defaultdict(list)
    for x in torch.as_tensor(a,device='cuda').split(12):
        x=x.float().contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.float16):
            vals={k:m(x).float().sigmoid() for k,m in nets.items()}
            vals['center']=nets['base'](x[:,1:2].expand_as(x).contiguous(memory_format=torch.channels_last)).float().sigmoid()
        z=(x-.25).clamp_min(0)
        def local(v):
            return F.avg_pool2d(v,17,1,8)
        den=local(z.square())
        sim=local(z*z[:,1:2])/(den*den[:,1:2]).clamp_min(1e-10).sqrt()
        gate=((1-.5*(sim[:,0]+sim[:,2])-.25)/.4).clip(0,1)
        vals['gate']=torch.lerp(vals['base'],vals['center'],gate)
        for k,v in vals.items():
            parts[k].append(v)
    return {k:torch.cat(v) for k,v in parts.items()}

def development(fold,nets,names,truth,cut=None):
    cols=[]
    props={tag:{} for tag in ALL}
    for name in names:
        x=normalize(th.read_raw(th.DATA,name))
        windows=np.stack([x[t-1:t+2] for t in range(4,26)])
        for tag,heat in infer(nets,windows).items():
            for t,ps in enumerate(peaks(heat,.1,1),4):
                if cut is None:
                    props[tag][name,t]=ps
                else:
                    g=truth[name,t]
                    z=ps[ps[:,2]>=cut[tag],:2]
                    cols.append(dict(fold=fold,record=name,t=t,model=tag,tp=len(match(g,z,3)),pred=len(z),gt=len(g)))
    if cut is None:
        thresholds=np.arange(.1,.91,.05).round(2)
        return {k:max(th.counts(truth,v,thresholds),key=lambda p:p[1]) for k,v in props.items()}
    return cols

def isolated(i):
    # 17.5 used indices 0..179, disjoint here.
    gen.N=128
    center,angle,snr,windows=source(10000+i)
    return np.stack([windows['both',p] for p in (0,4,8)]),np.array([center]),snr

def dense(i):
    gen.N=256
    n=(12,18,24)[i%3]
    snr=(8,16,26)[i//3%3]
    geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([17603,i]).spawn(4)]
    lines=gen.pilot.paths(geo,n)
    frame=gen.pilot.axes(lines,0)
    truth,_=intersections({k:np.rint(z*100).astype(int).tolist() for k,z in frame.items()},256,256)
    g=np.array([(r['x'],r['y']) for r in truth]).reshape(-1,2)
    t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in frame.values()])
    t/=np.linalg.norm(t,axis=1)[:,None]
    norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(n,1))
    bg=180+gaussian_filter(back.normal(0,1,(256,256)).astype('f'),12)*360
    eps=noise.standard_normal((3,256,256),dtype='f')
    def view(p,k):
        signal=gaussian_filter(gen.raster(lines,{j:z+p*norm[j] for j,z in frame.items()}),2)[16:-16,16:-16]
        return gen.pilot.shot(signal*(snr*10*np.sqrt(2*np.pi)*2),bg,eps[k])
    c=view(0,1)
    raw=np.stack([[view(-p,0),c,view(p,2)] for p in (0,4,8)])
    return normalize(raw.reshape(-1,256,256)).reshape(raw.shape),g,snr

def synthetic(fold,nets,cut,name,scenes):
    out=[]
    for pos in range(0,len(scenes),4):
        sub=scenes[pos:pos+4]
        windows=np.concatenate([x[0] for x in sub])
        for tag,heat in infer(nets,windows).items():
            a=heat.cpu().numpy()
            for j,ps in enumerate(peaks(heat,.1,1)):
                idx=j//3
                g,snr=sub[idx][1:]
                pred=ps[ps[:,2]>=cut[tag],:2]
                radius_scores=[]
                for x,y in g:
                    h=a.shape[1]
                    yy,xx=np.mgrid[max(0,int(y)-3):min(h,int(y)+4),max(0,int(x)-3):min(h,int(x)+4)]
                    radius_scores.append(float(a[j,yy,xx][(xx-x)**2+(yy-y)**2<=9].max()))
                out.append(dict(fold=fold,scene=pos+idx,kind=name,model=tag,p=(0,4,8)[j%3],snr=snr,
                            gt=len(g),tp=len(match(g,pred,3)),pred=len(pred),response=sum(radius_scores)))
    return out

if __name__=='__main__':
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    t=time.monotonic()
    iso=[isolated(i) for i in range(180)]
    curves=[dense(i) for i in range(90)]
    for windows,g,snr in iso+curves:
        assert np.array_equal(windows[:,1],np.stack([windows[0,1]]*3))
    print('scenes',len(iso),len(curves),sum(len(x[1]) for x in curves),flush=True)
    for j,(tr,cal,held) in enumerate(splits()):
        if (ROOT/f'synth{j}.csv').exists():
            continue
        if '--wait-fit' in sys.argv:
            while not (ROOT/f'{j}-late.pt').exists():
                if time.monotonic()-t>1000:
                    raise TimeoutError(j)
                time.sleep(3)
        nets=networks(j)
        cfg=development(j,nets,cal,truth)
        cut={k:v[0] for k,v in cfg.items()}
        save(f'cuts{j}',[dict(model=k,threshold=a,cal_f1=b) for k,(a,b) in cfg.items()])
        out=development(j,nets,held,truth,cut)
        save(f'dev{j}',out)
        print(j,'dev done',cut,round(time.monotonic()-t,1),flush=True)
        a=synthetic(j,nets,cut,'isolated',iso)+synthetic(j,nets,cut,'curved',curves)
        save(f'synth{j}',a)
        print(j,'synthetic done',round(time.monotonic()-t,1),flush=True)
