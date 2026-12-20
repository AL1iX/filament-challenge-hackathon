"""Post hoc localization of the Late false positives. No parameter updates."""
from train9 import ROOT,model,seeds,tags,f,torch,np,folds
from probe import th,normalize,peaks

@torch.inference_mode()
def main():
    f.ROOT=ROOT
    rows=[]
    name=folds[0][2][0]
    x=normalize(th.read_raw(th.DATA,name))
    data={'blank128':np.zeros((1,3,128,128),'f'),'blank512':np.zeros((1,3,512,512),'f'),
          'held_'+name:np.stack([x[t-1:t+2] for t in range(4,12)])}
    for seed in seeds:
        for tag in tags:
            m=model('late',seed).eval()
            ck=torch.load(ROOT/f'late-{seed}'/f'0-{tag}.pt',map_location='cpu',weights_only=True)
            m.load_state_dict(ck['weights'])
            for src,z in data.items():
                for amp in [False,True]:
                    with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                        h=m(torch.as_tensor(z,device='cuda').float().contiguous(memory_format=torch.channels_last)).float().sigmoid()
                    ps=np.concatenate(peaks(h,.1,1))
                    p=ps[ps[:,2]>=.60,:2]
                    dist=np.minimum(p,z.shape[-1]-1-p).min(1)
                    rows.append(dict(init=seed,tag=tag,source=src,amp=int(amp),pred=len(p),edge4=int((dist<4).sum()),
                            edge16=int((dist<16).sum()),high=int((h>=.60).sum()),maximum=float(h.max()),
                            middle=float(h[:,32:-32,32:-32].max())))
    f.save('audit',rows)

if __name__=='__main__':
    main()
