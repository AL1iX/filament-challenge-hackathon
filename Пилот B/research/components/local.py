"""Additional descriptive diagnostic after the initial development check.
Estimate shifts locally without assuming the entire image moves by a common amount.
"""
from experiment import ROOT,read,save,np,normalize,Strips
from detector import B,read_raw,DATA
from scipy.stats import spearmanr

def local(s,a,b):
    # Choose the closest bright peak after weighting its distance from center.
    if not s.count:
        return 0.
    z=[]
    for y in (a,b):
        yy=(y[:,:-2]+2*y[:,1:-1]+y[:,2:])/4
        yy*=np.exp(-.5*(s.offset[1:-1]/7)**2)
        j=yy.argmax(1).clip(1,yy.shape[1]-2)
        k=np.arange(s.count)
        u,v,w=yy[k,j-1],yy[k,j],yy[k,j+1]
        sub=(.5*(w-u)/np.maximum(2*v-u-w,1e-6)).clip(-.5,.5)
        z.append(s.offset[j+1]+.5*sub)
    return float(np.median(np.abs(z[1]-z[0])/2))

def main():
    rec=read(ROOT/'dev_records.csv')
    allowed={r['id'] for r in read(B.parent/'Пилот A/configs/synthetic_split.csv') if r['split']=='development'}
    for name in sorted({r['record'] for r in rec}):
        assert name in allowed
        images=normalize(read_raw(DATA,name))
        frames=[Strips(images[t]) for t in range(4,26)]
        for row in rec:
            if row['record']!=name:
                continue
            h=int(row['lag'])
            row['local']=np.median([local(s,s.values(images[t-h]),s.values(images[t+h])) for t,s in enumerate(frames,4)])
    save('local_dev',rec)
    out=[]
    for h in (2,4):
        for minimum in (1,10):
            sub=[r for r in rec if int(r['lag'])==h and int(r['count'])>=minimum]
            y,p=[np.array([float(r[k]) for r in sub]) for k in ('H4','local')]
            out.append(dict(h=h,minimum=minimum,n=len(y),proxy_mae=abs(y-p).mean(),rho=spearmanr(y,p).statistic,median=np.median(p)))
    save('local_summary',out)
    print(out[:1],out[2:3])
if __name__=='__main__':
    main()
