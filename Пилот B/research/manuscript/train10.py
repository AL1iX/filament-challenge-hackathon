from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'replication'
sys.path.insert(0,str(OLD))
from train9 import model,seeds,tags,f,torch,np,folds

def folder(j,seed,arch='point'):
    return (ROOT/f'fold{j}-{seed}') if j else (OLD/f'{arch}-{seed}')

def load(j,seed,tag,arch='point'):
    path=folder(j,seed,arch)/f'{j}-{tag}.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert (ck['kind'],ck['fold'],ck['seed'])==(tag,j,17610+j)
    m=model(arch,seed)
    m.load_state_dict(ck['weights'])
    return m.eval()

def main():
    print(torch.cuda.get_device_name(),flush=True)
    bank=f.bank()
    for j in [1,2]:
        data=f.train_data(folds[j][0])
        for seed in seeds:
            f.ROOT=folder(j,seed)
            f.ROOT.mkdir(exist_ok=True)
            f.net=lambda tag:model('point',seed)
            print(j,seed,flush=True)
            for tag in tags:
                f.fit(j,tag,data,bank)
        del data

if __name__=='__main__':
    main()
