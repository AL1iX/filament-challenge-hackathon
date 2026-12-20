from train10 import ROOT,OLD,load,seeds,tags,folds,np,torch,f
from probe import th,normalize,match,peaks
from scenes10 import render
from torch.nn.functional import pad

def configure(m,mode):
    for name,b in m.named_modules():
        if isinstance(b,torch.nn.Conv2d) and b.padding==(1,1):
            b.padding_mode='replicate' if mode in ('replicate',name.split('.')[0]) else 'zeros'

def infer(m,x,mode):
    x=torch.as_tensor(x,device='cuda').float().contiguous(memory_format=torch.channels_last)
    if mode=='halo':
        return m(pad(x,(32,)*4))[:,32:-32,32:-32]
    return m(x)

def audit(h):
    p=peaks(h.sigmoid(),.1,1)[0]
    z=p[p[:,2]>=.60,:2]
    return dict(pred=len(z),edge4=int((np.minimum(z,511-z).min(1)<4).sum()),maximum=float(h.sigmoid().max()))

@torch.inference_mode()
def main():
    f.ROOT=ROOT
    zero=np.zeros((1,3,512,512),'f')
    blank=[]
    for seed in seeds:
        for tag in tags:
            m=load(0,seed,tag,'late')
            for mode in ['orig','replicate','halo','l1','l2','mid','mix','d2','d1']:
                configure(m,mode)
                blank.append(dict(init=seed,tag=tag,mode=mode,**audit(infer(m,zero,mode))))
    f.save('blank',blank)
    print('blank',flush=True)
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    data=[(n,normalize(th.read_raw(th.DATA,n))) for n in folds[0][2]]
    pairs=[render(i)[:2] for i in range(180)]
    z=np.concatenate([v[0][0] for v in pairs])
    col,row=np.rint([v[1] for v in pairs]).astype(int).T
    ref=f.read(OLD/'held_records.csv')
    rows=[]
    for seed in seeds:
        for tag in tags if seed==17912 else ['base']:
            m=load(0,seed,tag,'late')
            for mode in ['orig','replicate','halo']:
                configure(m,mode)
                logs=[]
                for i in range(0,len(z),24):
                    h=infer(m,z[i:i+24],mode).reshape(-1,4,128,128)
                    ids=np.arange(i//4,i//4+len(h))
                    logs.append(h[np.arange(len(h)),:,row[ids],col[ids]].cpu().numpy())
                a=np.concatenate(logs)
                if mode=='orig':
                    orig=a
                d=(a[:,:2].mean(1)-a[:,2:].mean(1)).mean()
                counts=np.zeros(5,int)
                for name,x in data:
                    for t in range(4,26,6):
                        times=np.arange(t,min(t+6,26))
                        h=infer(m,x[times[:,None]+np.arange(-1,2)],mode)
                        for u,p in zip(times,peaks(h.sigmoid(),.1,1)):
                            q=p[p[:,2]>=.60,:2]
                            g=truth[name,u]
                            counts+=[len(match(g,q,3)),len(q),len(g),len(q) if len(g)==0 else 0,
                                     (np.minimum(q,511-q).min(1)<4).sum()]
                tp,p,g,empty,edge=counts
                r=[v for v in ref if v['arch']=='late' and int(v['init'])==seed and v['tag']==tag and v['mode']=='actual']
                rows.append(dict(init=seed,tag=tag,mode=mode,D=d,max_logit_change=abs(a-orig).max(),
                      tp=tp,fp=p-tp,gt=g,empty_fp=empty,edge_predictions=edge,f1=200*tp/(p+g),
                      pred_diff_vs_17_9=p-sum(int(v['pred']) for v in r)))
                f.save('boundary',rows)
            print(seed,tag,flush=True)
if __name__=='__main__':
    main()
