"""Paired inference; rows of the resampling matrix are shared across conditions."""
from rules import *
def ci(x,alpha=5):
    lo,hi=np.percentile(x[1:],[alpha/2,100-alpha/2])
    return dict(value=x[0],lo=lo,hi=hi)

def curves(a,w):
    return f((w@a[...,:3].reshape(len(a),-1)).reshape(len(w),3,3,7,3))

def design(width,ratio):
    x=np.log2(np.array(D)[None,1:]/(width[:,None] if ratio else np.ones((3,1))))
    return np.column_stack([np.repeat(np.eye(3),6,axis=0),x.ravel(),x.ravel()**2])

def centered(y):
    return y-y.mean(-1,keepdims=True)

def main():
    conf=json.loads((OUT/'targets.json').read_text())
    for k,file in [('cal','cal.csv'),('plan','PLAN.md'),('code','rules.py')]:
        assert digest((OUT/file).read_bytes())==conf[k]
    cal=load('cal')
    a=load('hold')
    rng=np.random.default_rng(17303)
    w=np.ones((20001,144))
    for j in range(9):
        w[1:,j::9]=rng.multinomial(16,np.full(16,1/16),size=20000)
    p=curves(a,w)
    train=curves(cal,np.ones((1,72)))[0]
    cw=np.median(cal[:,0,:,0,4],axis=0)
    width=np.median(a[:,0,:,0,4],axis=0)
    print('gt',a[:,0,0,0,2].sum(),'empty',sum(a[:,0,0,0,2]==0),'width',width)
    table,contrasts,shape=[],[],[]
    for j,mode in enumerate(MODES):
        for k,s in enumerate(SIG):
            z=p[:,j,k,:]
            freq=np.bincount(z[1:].argmax(1),minlength=7)/20000
            for i,d in enumerate(D):
                table.append(dict(mode=mode,sigma=s,width=width[k],d=d,median_move=np.median(a[:,j,k,i,5]),
                       **ci(z[:,i]),best_fraction=freq[i],cal=train[j,k,i]))
            print(mode,s,np.round(z[0],2),'peak',D[z[0].argmax()],round(freq[z[0].argmax()],3))
            for i in [2,6]:
                alpha=2.5 if j==0 and k==1 else 5
                contrasts.append(dict(mode=mode,sigma=s,contrast='5_vs_'+str(D[i]),level=100-alpha,**ci(z[:,4]-z[:,i],alpha)))
        delta=p[:,j,:,5]-p[:,j,:,3]
        contrasts.append(dict(mode=mode,sigma='all',contrast='width_interaction',level=95,**ci(delta[:,2]-delta[:,0])))
        if j:
            contrasts.append(dict(mode=mode,sigma=2,contrast='extra_loss_5_20',level=95,
                       **ci(p[:,j,1,4]-p[:,j,1,6]-p[:,0,1,4]+p[:,0,1,6])))
        errs=[]
        for ratio in [False,True]:
            beta=np.linalg.lstsq(design(cw,ratio),train[j,:,1:].ravel(),rcond=None)[0]
            y=(design(width,ratio)@beta).reshape(3,6)
            errs.append(np.sqrt(np.mean((centered(y)-centered(p[:,j,:,1:]))**2,axis=(1,2))))
        shape.append(dict(mode=mode,px=errs[0][0],ratio=errs[1][0],**ci(errs[1]-errs[0])))
    save('curves',table)
    save('contrasts',contrasts)
    save('shape',shape)
    perf={}
    policies=[]
    for rule in ['1','2','4','px','ratio','image']:
        ids=choice(a,rule,conf[rule]) if rule in ('px','ratio','image') else np.full((144,3,3,4),list(H).index(int(rule)))
        b=select(a,ids)
        perf[rule]=f(w@b.sum((1,2,3)))
        for ref in ('1','2','4'):
            if ref in perf:
                policies.append(dict(rule=rule,ref=ref,f1=perf[rule][0],**ci(perf[rule]-perf[ref]),
                   h1=(ids==0).sum(),h2=(ids==1).sum(),h4=(ids==2).sum()))
        print(rule,policies[-min(len(perf),3)])
    save('policy',policies)
    # Diagnostic added after observing development step frequencies.
    feature=[]
    for tag,values in [('cal',cal[:,:,:,1:5,3].ravel()),('hold',a[:,:,:,1:5,3].ravel()),
                       ('development',np.array([float(x['d1']) for x in read(OUT/'steps.csv')]))]:
        feature.append(dict(data=tag,minimum=values.min(),median=np.median(values),maximum=values.max(),below=np.mean(values<conf['image'])))
    save('feature',feature)
if __name__=='__main__':
    main()
