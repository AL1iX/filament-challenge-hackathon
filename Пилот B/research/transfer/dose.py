from pathlib import Path
import sys,json
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'remedy'
sys.path.insert(0,str(OLD))
import fit as f
from fit import np,torch,th
NEW=['mix2','mix4','only2','only4']
TAGS=['base','still',*NEW,'motion']
folds=list(f.splits())
assert json.loads((OLD/'splits.json').read_text())==json.loads(json.dumps(folds))
assert th.BATCH==64
f.ROOT=OUT

def train(j,data,aug,tag):
    orig=th.batch
    rng=np.random.default_rng(17710+j)
    n=int(tag[-1])//2
    sel=[*range(n),*range(4,4+n)]
    def batch(*args):
        x,y=orig(*args)
        ids=torch.as_tensor(2*rng.integers(512,size=8)+np.arange(8)//4,device='cuda')
        a=aug[0][ids]
        if tag.startswith('mix'):
            x[20:28]=a[:,:3].float()
            y[20:28]=aug[1][ids]
        slots=[20+k for k in sel]
        x[slots]=a[sel][:,[3,1,4]].float()
        y[slots]=aug[1][ids[sel]]
        return x,y
    th.batch=batch
    try:
        f.fit(j,tag,data,None)
    finally:
        th.batch=orig
    if tag.startswith('mix'):
        for r,s in zip(f.read(OUT/f'{j}-{tag}.csv'),f.read(OLD/f'{j}-motion.csv')):
            for k in ['center','target']:
                assert abs(float(r[k])-float(s[k]))<0.1,(k,r,s)

if __name__=='__main__':
    print(torch.cuda.get_device_name(),flush=True)
    bank=f.bank()
    for j,(tr,cal,held) in enumerate(folds):
        data=f.train_data(tr)
        for tag in NEW:
            train(j,data,bank,tag)
        del data
