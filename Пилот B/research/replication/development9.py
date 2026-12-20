from train9 import ROOT,arches,seeds,tags,f,torch,np,folds,model
from probe import normalize,match,peaks,th
import time

@torch.inference_mode()
def main():
    f.ROOT=ROOT
    held=folds[0][2]
    assert len(held)==15 and not set(held)&set(folds[0][0])
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    data=[(n,normalize(th.read_raw(th.DATA,n))) for n in held]
    rows=[]
    totals={}
    for seed in seeds:
        for arch in arches:
            for tag in tags:
                path=ROOT/f'{arch}-{seed}'/f'0-{tag}.pt'
                start=time.monotonic()
                while not path.exists():
                    if time.monotonic()-start>600:
                        raise TimeoutError(path)
                    time.sleep(5)
                ck=torch.load(path,map_location='cpu',weights_only=True)
                m=model(arch,seed).eval()
                m.load_state_dict(ck['weights'])
                for mode in ('actual','repeat'):
                    counts=[]
                    for name,x in data:
                        total=np.zeros(4,dtype=int)
                        for lo in range(4,26,8):
                            times=range(lo,min(lo+8,26))
                            idx=np.array(list(times))[:,None]+np.array([-1,0,1])*(mode=='actual')
                            z=torch.as_tensor(x[idx],device='cuda').float().contiguous(memory_format=torch.channels_last)
                            heat=m(z).sigmoid()
                            for t,p in zip(times,peaks(heat,.1,1)):
                                g=truth[name,t]
                                q=p[p[:,2]>=.60,:2]
                                total+=[len(match(g,q,3)),len(q),len(g),len(q) if len(g)==0 else 0]
                        counts.append(total)
                        rows.append(dict(arch=arch,tag=tag,init=seed,mode=mode,record=name,
                                         **dict(zip(['tp','pred','gt','empty_fp'],total))))
                    totals.setdefault((arch,tag,mode),[]).append(counts)
            print(seed,arch,flush=True)
    f.save('held_records',rows)
    boot=np.random.default_rng(17903).multinomial(15,np.ones(15)/15,size=20000).astype(float)
    def score(a):
        return 200*a[...,0]/(a[...,1]+a[...,2])
    def ci(a,b):
        return str(np.percentile(score(boot@a)-score(boot@b),[2.5,97.5]).round(3).tolist())
    out=[]
    for arch in arches:
        for tag in tags:
            v=np.array(totals[arch,tag,'actual'])
            a=v.sum(0)
            b=np.sum(totals[arch,tag,'repeat'],0)
            s=np.sum(totals[arch,'still','actual'],0)
            assert np.array_equal(a[:,2],s[:,2]) and np.array_equal(a[:,2],b[:,2])
            tp,p,g,empty=a.sum(0)
            out.append(dict(arch=arch,tag=tag,f1=score(a.sum(0)),tp=tp,fp=p-tp,gt=g,empty_fp=empty,
                    seeds=str(score(v.sum(1)).round(2).tolist()),repeat=score(b.sum(0)),
                    context_ci=ci(a,b),vs_still_ci=ci(a,s)))
    f.save('held_summary',out)

if __name__=='__main__':
    main()
