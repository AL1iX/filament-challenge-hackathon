from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'significance'))
from probe import f,torch,np,folds
seeds=range(17910,17913)
arches=['point','late']
tags=['base','still','motion']
factory=f.net

def model(arch,seed):
    torch.manual_seed(seed)
    return factory(arch)

def main():
    print(torch.cuda.get_device_name(),flush=True)
    data=f.train_data(folds[0][0])
    bank=f.bank()
    for seed in seeds:
        for arch in arches:
            f.ROOT=ROOT/f'{arch}-{seed}'
            f.ROOT.mkdir(exist_ok=True)
            # fit resets the CUDA and numpy data streams after the model is built.
            f.net=lambda tag:model(arch,seed)
            print(arch,seed,flush=True)
            for tag in tags:
                f.fit(0,tag,data,bank)

if __name__=='__main__':
    main()
