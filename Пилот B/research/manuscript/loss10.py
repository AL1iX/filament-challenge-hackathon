from train10 import ROOT,load,model,folds,np,torch,f
from boundary import infer,audit,render,normalize,match,peaks,th

def full(logits,y):
    a=logits.float()
    p=a.sigmoid()
    dice=1-(2*(p*y).sum()+1)/(p.square().sum()+y.square().sum()+1)
    return dice+40*torch.nn.functional.binary_cross_entropy_with_logits(a,y)

@torch.inference_mode()
def measure(m):
    blank=audit(infer(m,np.zeros((1,3,512,512),'f'),'orig'))
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    tp=p=g=edge=0
    for name in folds[0][2]:
        x=normalize(th.read_raw(th.DATA,name))
        for t in range(4,26,6):
            times=np.arange(t,min(t+6,26))
            h=infer(m,x[times[:,None]+np.arange(-1,2)],'orig')
            for u,ps in zip(times,peaks(h.sigmoid(),.1,1)):
                q=ps[ps[:,2]>=.60,:2]
                z=truth[name,u]
                tp+=len(match(z,q,3))
                p+=len(q)
                g+=len(z)
                edge+=int((np.minimum(q,511-q).min(1)<4).sum())
    vals=[]
    for i in range(180):
        z,q,*_=render(i)
        col,row=np.rint(q).astype(int)
        h=infer(m,z[0],'orig')[:,row,col]
        vals.append((h[:2].mean()-h[2:].mean()).item())
    return dict(blank=blank['pred'],peak=blank['maximum'],tp=tp,fp=p-tp,gt=g,edge=edge,
                f1=200*tp/(p+g),D=np.mean(vals))

def main():
    data=f.train_data(folds[0][0])
    old=load(0,17912,'base','late')
    rows=[]
    f.net=lambda tag:model('late',17912)
    for mode,fn in [('replay',th.objective),('full',full)]:
        f.ROOT=ROOT/mode
        f.ROOT.mkdir(exist_ok=True)
        th.objective=fn
        f.fit(0,'base',data,None)
        m=model('late',17912)
        m.load_state_dict(torch.load(f.ROOT/'0-base.pt',map_location='cpu',weights_only=True)['weights'])
        eq=all(torch.equal(v,old.state_dict()[k]) for k,v in m.state_dict().items())
        rows.append(dict(mode=mode,identical=int(eq),**measure(m.eval())))
        print(rows[-1],flush=True)
        f.ROOT=ROOT
        f.save('loss',rows)
if __name__=='__main__':
    main()
