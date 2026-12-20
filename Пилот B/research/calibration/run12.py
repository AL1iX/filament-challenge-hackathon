from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'revision'))
from audit import analytic,load,seeds,torch,np,f
from presence import raster
from probe import peaks,match,normalize,th
from train10 import folds
from scenes import scene
from itertools import product
f.ROOT=ROOT
srcs=['moffat','raster']
runs=list(product(range(3),seeds,['still','motion']))
def pairs(offset,n,cal=False):
    data=[]
    for i in range(offset,offset+n):
        q,vs,g=analytic(i)
        for k in ([1] if cal else [0,1]):
            data.append(('moffat',i,vs[k][2],[] if k else [q]))
            u=np.random.default_rng([17803,60000+i]).uniform(54,73,2)
            data.append(('raster',i,raster(60000+i,g[k]),[] if k else [u]))
    return data

def heatmaps(net,batch):
    x=torch.as_tensor(np.stack([v[2] for v in batch]),device='cuda').float().contiguous(memory_format=torch.channels_last)
    return net(x).sigmoid()

def evaluate(net,data,params,cuts,bs=32):
    for start in range(0,len(data),bs):
        batch=data[start:start+bs]
        for (src,i,x,gt),p in zip(batch,peaks(heatmaps(net,batch),.1,1)):
            for mode,cut in cuts.items():
                z=p[p[:,2]>=cut,:2]
                yield dict(**params,source=src,scene=i,mode=mode,gt=len(gt),tp=len(match(gt,z,3)),pred=len(z))

def digests(data):
    return [hashlib.sha256(v[2].tobytes()).hexdigest() for v in data]

@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(),flush=True)
    cal=pairs(12000,240,True)
    dig=digests(cal)
    assert len(set(dig))==480
    levels={}
    thresholds=[]
    for j,s,t in runs:
        net=load(j,s,t)
        p=torch.cat([heatmaps(net,cal[k:k+32]).amax((1,2)) for k in range(0,len(cal),32)]).cpu().numpy()
        cuts=levels[j,s,t]=dict(fixed=[.60,.70,.65][j])
        for h,src in enumerate(srcs):
            a=p[h::2]
            cut=float(max(.1,np.nextafter(np.sort(a)[-25],np.float32(np.inf))))
            assert sum(a>=cut)<=24
            cuts[src]=cut
            thresholds.append(dict(fold=j,init=s,tag=t,source=src,cut=cut,events=sum(a>=cut)))
    f.save('thresholds',thresholds)
    print('frozen',flush=True)
    testpairs=pairs(13000,300)
    assert len(set(dig+digests(testpairs)))==1680
    dense=[]
    for i in range(14000,14180):
        z,g,cases,_,_=scene(i,True)
        dense.extend((c,i,x,g) for c,x in zip(cases,z) if c!='eight')
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    for j,(_,_,held) in enumerate(folds):
        dev=[]
        for name in held:
            assert name not in folds[j][0]
            x=normalize(th.read_raw(th.DATA,name))
            dev.extend(('dev',name+'_'+str(t),x[t-1:t+2],truth[name,t]) for t in range(4,26))
        for s,t in product(seeds,['still','motion']):
            net=load(j,s,t)
            params=dict(fold=j,init=s,tag=t)
            rows=[]
            for sample,bs in [(testpairs,48),(dense,16),(dev,8)]:
                rows.extend(evaluate(net,sample,params,levels[j,s,t],bs))
            f.save(f'counts-{j}-{s}-{t}',rows)
            print(j,s,t,len(rows),flush=True)
if __name__=='__main__':
    main()
