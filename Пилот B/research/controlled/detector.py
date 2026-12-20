"""Only independent repeat checkpoints, no submission imports or weights."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
B=BASE.parents[1]
CONFIRM=sys.argv[1:]==['--confirm']
HERE=BASE/'confirm' if CONFIRM else BASE
COUNT,SEED=(207,17172026) if CONFIRM else (180,1702)
sys.path.insert(0,str(B/'src'))
from heatmap import normalize,peaks
from detect_heatmap import load_net
from geometry import read_raw
from ground_truth import DATA, intersections
from metrics import match

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (HERE/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def digest(a):
    return hashlib.sha256(a).hexdigest()

def models(folds):
    paths=[B/'результаты/repeat'/f'fold-{j}.pt' for j in folds]
    return [load_net(p,'cuda') for p in paths],{p.name:digest(p.read_bytes()) for p in paths}

@torch.inference_mode()
def detect(nets,windows):
    # Evaluate only the middle frame of each triplet. Same transforms as aligned(...,8).
    stack=torch.as_tensor(windows,device='cuda')
    probs=[]
    for batch in stack.split(12):
        x=batch.float().contiguous(memory_format=torch.channels_last)
        outs=[]
        with torch.autocast('cuda',dtype=torch.float16):
            for net in nets:
                maps=[]
                for trans in (False,True):
                    clip=x.transpose(-1,-2) if trans else x
                    views=[]
                    for dims in ((),(-1,),(-2,),(-2,-1)):
                        logits=net(clip.flip(dims) if dims else clip)
                        views.append((logits.flip(dims) if dims else logits).float().sigmoid())
                    p=torch.stack(views).mean(0)
                    maps.append(p.transpose(-1,-2) if trans else p)
                outs.append(torch.stack(maps).mean(0).half().float())
        probs.append(torch.stack(outs).mean(0))
    prob=torch.cat(probs)
    raw=peaks(prob,.25,1)
    return [v[v[:,2]>=.47] for v in raw]

def check(name='S0001'):
    assert name in {'S0001','S0072'}
    folds=[int(x['fold']) for x in read(B/'результаты/repeat/folds.csv') if x['record']==name]
    assert len(folds)==3
    nets,_=models(folds)
    stack=normalize(read_raw(DATA,name))
    ref=read(B/'прогоны/encounters-v1'/(name+'.csv'))
    stats=[]
    for lag in (1,2,4):
        windows=np.stack([stack[[t-lag,t,t+lag]] for t in range(4,26)])
        for t,ps in enumerate(detect(nets,windows),4):
            gt=[(float(v['x']),float(v['y'])) for v in ref if int(v['lag'])==lag and int(v['frame'])==t and float(v['score'])>=.47]
            hits=match(gt,ps[:,:2],.05)
            assert len(hits)==len(gt)==len(ps),(lag,t,len(hits),len(gt),len(ps))
            stats.append(dict(lag=lag,t=t,n=len(gt),max_px=max([v[2] for v in hits],default=0)))
    save('check' if name=='S0001' else 'dense_check',stats)
    print(torch.cuda.get_device_name(),folds,sum(x['n'] for x in stats),max(x['max_px'] for x in stats))

if __name__=='__main__':
    assert not CONFIRM
    check()
    check('S0072')
