"""Paired leave-one-record-out diagnostics. No detector training or weight access."""
from collections import defaultdict
import numpy as np
import torch
from measure import HERE, read, save


def predict(x,y,ids,binary):
    # One fold per batch member. All preprocessing uses only in-fold values.
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float64,device='cuda')
    val = tensor(ids[None,:]==np.arange(ids.max()+1)[:,None])
    train = 1-val
    raw = tensor(np.nan_to_num(x))
    den = (train@tensor(np.isfinite(x))).clamp(min=1)
    mean = train@raw/den
    sd = (train@raw.square()/den-mean.square()).clamp(min=1e-8).sqrt()
    z = ((raw[None]-mean[:,None])/sd[:,None])*tensor(np.isfinite(x))
    z = torch.cat([torch.ones_like(z[:,:,:1]),z.clamp(-6,6)],2)
    beta = torch.zeros_like(z[:,:1,:]).transpose(1,2)
    penalty = torch.eye(z.shape[2],device='cuda',dtype=z.dtype)*2
    penalty[0,0] = 0
    for _ in range(12 if binary else 1):
        p = (z@beta).squeeze(2)
        if binary:
            p = p.sigmoid()
        w = train*p*(1-p) if binary else train
        xt = z.transpose(1,2)
        grad = xt@((p-tensor(y))*train).unsqueeze(2)+penalty@beta
        hessian = xt@(z*w.unsqueeze(2))+penalty
        beta -= torch.linalg.solve_ex(hessian,grad)[0]
    p = (z@beta).squeeze(2)
    pred = ((p.sigmoid() if binary else p)*val).sum(0).cpu().numpy()
    assert np.isfinite(pred).all()
    return pred


def compare(rows,task,lag,report,folds):
    names,ids = np.unique([r['record'] for r in rows],return_inverse=True)
    def col(k):
        return np.array([float(r[k]) for r in rows])
    y = col('hit1')-col('hit')
    base = [col('angle'),np.log1p(col('near')),np.log1p(col('border')),
            col('density'),col('snr')]+[col('camera')==v for v in np.unique(col('camera'))]
    # Same transform for raw and normalized displacement except for scale.
    x = dict(H1=[col('speed')],H2=[col('travel')],H3=[col('travel')/col('width')],
             H4=[col('normal')],H5=[col('shift')],H6=[col('shift')/col('width')],
             H7=[col('present')==j for j in (0,1)],
             PSF3=[col('travel')/col('psf')],PSF6=[col('shift')/col('psf')])
    for key in x:
        if key!='H7':
            x[key] = [np.log(v+.05) for v in x[key]]
    models = {'base':[],**x,'regime':[np.array([r['regime']=='fast' for r in rows])],
              'available':[col('unique'),col('axes')]}
    control = models['regime']+[col('tips'),col('axes'),np.log1p(col('enddist'))]+x['H7']
    models.update(endpoint=[col('tips')],distance=[np.log(col('distance')+.05)],
                  interior=[np.log(col('inside')+.05)],control=control)
    for k in ('H1','H2','H4','H5','H6'):
        models['control+'+k] = control+x[k]
    for key in list(x)[:6]:
        models['H7+'+key] = x['H7']+x[key]
    models['combined'] = sum((x[k] for k in ('H1','H2','H4','H5','H7')),[])
    for key in ('H1','H2','H4','H5','H7'):
        models['without'+key] = sum((x[k] for k in ('H1','H2','H4','H5','H7') if k!=key),[])
    errors = {}
    counts = np.bincount(ids)
    boot = np.random.default_rng(1402).integers(len(names),size=(10000,len(names)))
    for key,extra in models.items():
        pred = predict(np.column_stack(base+extra),y,ids,task!='net')
        errors[key] = np.bincount(ids,weights=(pred-y)**2)
    for i,name in enumerate(names):
        folds.append(dict(task=task,lag=lag,record=name,n=counts[i],
                          **{k:v[i] for k,v in errors.items()}))
    def score(key,ref):
        diff = errors[ref]-errors[key]
        lo,hi = np.percentile(diff[boot].sum(1)/counts[boot].sum(1),[2.5,97.5])
        report.append(dict(task=task,lag=lag,model=key,reference=ref,n=len(y),records=len(names),
                           mean=y.mean(),mse=errors[key].sum()/len(y),gain=diff.sum()/len(y),
                           low=lo,high=hi,wins=sum(diff>1e-10)))
    for key in models:
        if key.startswith('without'):
            score('combined',key)
        else:
            score(key,'H7' if key.startswith('H7+') else 'control' if key.startswith('control+') else 'base')
    for k in ('H1','H2','distance','endpoint'):
        score('H4',k)
    for k,j in [('H3','H2'),('H6','H5'),('H7','H1'),('H7','H4'),('H7','H5'),('combined','H7')]:
        score(k,j)


def describe(rows,h,out):
    def group(by,label,r):
        a,b = int(r['hit1']),int(r['hit'])
        v = counts[by,label]
        v[0] += 1
        v[1] += a
        v[2] += a*(1-b)
        v[3] += (1-a)*b
    counts = defaultdict(lambda:np.zeros(4,int))
    for r in rows:
        group('all','all',r)
        for k in ('regime','present','unique'):
            group(k,r[k],r)
        group('regime_present',r['regime']+r['present'],r)
        group('tips',r['tips'],r)
        if r['axes']=='4':
            group('tips_complete',r['tips'],r)
            group('tips_complete_'+r['regime'],r['tips'],r)
        angle = int(float(r['angle'])>=30)+int(float(r['angle'])>=60)
        group('angle',angle,r)
        if r['unique']=='2':
            group('stable_angle',angle,r)
            group('stable_eta',np.digitize(float(r['shift'])/float(r['width']),[.25,.5,1]),r)
        for k in ('speed','travel','normal','shift'):
            if np.isfinite(float(r[k])):
                group(k,np.digitize(float(r[k]),[1,2,4,8]),r)
    for (by,label),(n,tp,lost,gained) in counts.items():
        out.append(dict(lag=h,by=by,label=label,n=n,tp1=tp,lost=lost,gained=gained,
                        risk=lost/max(1,tp),net=(lost-gained)/n))


def events(rows,h,out):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['record'],r['pair']].append(r)
    totals = defaultdict(lambda:np.zeros(4,int))
    for seq in pairs.values():
        runs = []
        for r in seq:
            if not runs or int(r['t'])>int(runs[-1][-1]['t'])+1:
                runs.append([])
            runs[-1].append(r)
        for run in runs:
            a = max(int(r['hit1']) for r in run)
            b = max(int(r['hit']) for r in run)
            for k in ['all','length'+str(min(5,len(set(r['t'] for r in run)))),
                      'max_present'+str(max(int(r['present']) for r in run))]:
                totals[k] += [1,a,a*(1-b),(1-a)*b]
    assert totals['all'][0]==720 and totals['all'][1]==598
    assert totals['all'][2]-totals['all'][3]=={2:29,4:59}[h]
    for k,(n,tp,lost,gained) in totals.items():
        out.append(dict(lag=h,group=k,n=n,seen1=tp,lost=lost,gained=gained))


if __name__=='__main__':
    data = list(read(HERE/'points.csv'))
    report,folds,summary,episodes = [],[],[],[]
    for h in (4,2):
        rows = [r for r in data if int(r['lag'])==h]
        hits = [r for r in rows if int(r['hit1'])]
        assert len(hits)==1818
        describe(rows,h,summary)
        events(rows,h,episodes)
        compare(hits,'lost',h,report,folds)
        compare([r for r in hits if r['tips']=='0' and r['axes']=='4'],'inside',h,report,folds)
        compare([r for r in hits if int(r['unique'])>0],'visible',h,report,folds)
        compare(rows,'net',h,report,folds)
        compare([r for r in hits if r['unique']=='2' and r['axes']==r['velocities']=='4'],
                'stable',h,report,folds)
    for k,v in [('scores',report),('folds',folds),('groups',summary),('events',episodes)]:
        save(k,v)
    for r in report:
        if r['lag']==4 and r['reference']=='base':
            print(r['task'],r['model'],round(1000*r['gain'],3),r['wins'])
