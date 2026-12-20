from evaluate9 import ROOT,f,np,torch,arches,seeds,tags,model,cases,render,previous
import time

@torch.inference_mode()
def main():
    grid=[1,2,3,4,5,6,8,10]
    cases.clear()
    for d in grid:
        for i,k in enumerate([(-d,-d),(d,d),(-d,d),(d,-d)]):
            cases[d,i]=k
    data=[]
    for src in ['moffat','raster']:
        for i in range(240):
            z,q=render(i,5) if src=='moffat' else previous(30000+i)
            v=z.reshape(-1,4,3,128,128)
            assert np.array_equal(v[:,:2,0],v[:,2:,0]) and np.array_equal(v[:,:2,2],v[:,3:1:-1,2])
            col,row=np.rint(q).astype(int)
            data.append((src,i,z,row,col))
    print(len(data),flush=True)
    f.ROOT=ROOT
    rows=[]
    for seed in seeds:
        for arch in arches:
            for tag in tags:
                folder=ROOT/f'{arch}-{seed}'
                path=folder/f'eval-{tag}.csv'
                start=time.monotonic()
                while not path.exists():
                    if time.monotonic()-start>600:
                        raise TimeoutError(path)
                    time.sleep(5)
                time.sleep(.25)
                ref=[r for r in f.read(path) if r['gt']=='1']
                assert len(ref)==len(data)
                m=model(arch,seed).eval()
                m.load_state_dict(torch.load(folder/f'0-{tag}.pt',map_location='cpu',weights_only=True)['weights'])
                vals=[]
                for k,(src,i,z,row,col) in enumerate(data):
                    x=torch.as_tensor(z,device='cuda').float().contiguous(memory_format=torch.channels_last)
                    y=m(x)[:,row,col].reshape(-1,4)
                    vals.append((y[:,:2].mean(1)-y[:,2:].mean(1)))
                v=torch.stack(vals).cpu().numpy()
                old=np.array([(float(r['left'])+float(r['right'])-float(r['forward'])-float(r['back']))/2 for r in ref])
                err=abs(old-v[:,3]).max()
                assert err<.005,err
                for src,a in zip(['moffat','raster'],np.split(v,2)):
                    for d,val in zip(grid,a.mean(0)):
                        rows.append(dict(source=src,arch=arch,tag=tag,init=seed,distance=d,D=val,check=err))
            print(seed,arch,flush=True)
    f.save('range',rows)

if __name__=='__main__':
    main()
