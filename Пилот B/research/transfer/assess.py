from scenes import *
from metrics import match
from heatmap import peaks
import time
from collections import defaultdict

def networks(j):
    nets={}
    for tag in TAGS:
        root=OUT if tag in NEW else OLD
        state=torch.load(root/f'{j}-{tag}.pt',map_location='cpu',weights_only=True)
        assert (state['kind'],state['fold'],state['seed'])==(tag,j,17610+j)
        m=f.net(tag)
        m.load_state_dict(state['weights'])
        nets[tag]=m.eval()
    return nets

@torch.inference_mode()
def measure(j,nets,cut,windows,meta):
    for pos in range(0,len(windows),12):
        arr=windows[pos:pos+12]
        x=torch.as_tensor(arr,device='cuda').float().contiguous(memory_format=torch.channels_last)
        for tag,m in nets.items():
            with torch.autocast('cuda',dtype=torch.float16):
                heat=m(x).float().sigmoid()
            for h,ps in enumerate(peaks(heat,.1,1)):
                idx,case,snr,digest,g=meta[pos+h]
                z=ps[ps[:,2]>=cut,:2]
                yield dict(fold=j,model=tag,cut=cut,scene=idx,case=case,snr=snr,digest=digest,
                           tp=len(match(g,z,3)),pred=len(z),gt=len(g))

def main():
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    data={}
    for key,count in [('pair',240),('dense',180)]:
        data[key]=[scene(i,key=='dense') for i in range(count)]
        assert len({s[-1] for s in data[key]})==count
        print(key,sum(len(s[1]) for s in data[key]),flush=True)
    for j,(train,cal,held) in enumerate(folds):
        cut=[.60,.70,.65][j]
        assert float(next(s['threshold'] for s in f.read(OLD/f'cuts{j}.csv') if s['model']=='base'))==cut
        if (OUT/f'dev{j}.csv').exists():
            continue
        start=time.monotonic()
        while not (OUT/f'{j}-only4.pt').exists():
            if time.monotonic()-start>1200:
                raise TimeoutError(j)
            time.sleep(3)
        nets=networks(j)
        for key,scenes in data.items():
            rows=[]
            for pos in range(0,len(scenes),12):
                batch=scenes[pos:pos+12]
                meta=[(pos+i,k,snr,digest,g) for i,(_,g,cases,snr,digest) in enumerate(batch) for k in cases]
                rows.extend(measure(j,nets,cut,np.concatenate([s[0] for s in batch]),meta))
            f.save(key+str(j),rows)
            print(j,key,len(rows),flush=True)
        rows=[]
        for name in held:
            x=normalize(th.read_raw(th.DATA,name))
            windows=np.stack([x[t-1:t+2] for t in range(4,26)])
            meta=[(name,t,'','',truth[name,t]) for t in range(4,26)]
            rows.extend(measure(j,nets,cut,windows,meta))
        f.save('dev'+str(j),rows)
        print(j,'dev',len(rows),flush=True)

if __name__=='__main__':
    main()
