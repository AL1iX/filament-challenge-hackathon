from dose import *
import stats
from collections import defaultdict

def interval(a):
    x,y=np.percentile(a[1:],[2.5,97.5])
    return [a[0],x,y]

def load(key,selected):
    idx=defaultdict(lambda:np.zeros((len(TAGS),5)))
    digest={}
    cases=set()
    seen=set()
    for j in selected:
        for r in f.read(OUT/f'{key}{j}.csv'):
            k=TAGS.index(r['model'])
            s,c=r['scene'],r['case']
            assert int(r['fold'])==j and float(r['cut'])==[.6,.7,.65][j]
            assert (k,s,c,j) not in seen
            seen.add((k,s,c,j))
            if key=='dev':
                assert s in folds[j][2] and 4<=int(c)<=25
                c='all'
            else:
                assert digest.setdefault(s,r['digest'])==r['digest']
            cases.add(c)
            t,n,g=[int(r[z]) for z in ('tp','pred','gt')]
            assert 0<=t<=min(n,g)
            idx[c,s][k]+=[t,n,g,n if not g else 0,int(g==0)]
    count={'dev':330,'pair':240*13,'dense':180*4}[key]
    assert len(seen)==count*len(TAGS)*len(selected),(key,len(seen),count)
    names=sorted({s for c,s in idx})
    if key=='dev':
        assert len(names)==15*len(selected)
        speed={r['record']:r['regime'] for r in f.read(OLD.parent/'kinematics/optics.csv')}
        labels=[speed[s] for s in names]
        if len(selected)==3:
            assert sum(idx['all',s][0,2] for s in names)==2387
            assert sum(idx['all',s][0,4] for s in names)==365
        for r in f.read(OLD/'diagnostic_records.csv'):
            if r['rule']=='base' and r['mode']=='actual' and r['model'] in TAGS and r['record'] in names:
                ref=[int(r[z]) for z in ['tp','pred','gt','empty_fp']]
                assert list(idx['all',r['record']][TAGS.index(r['model']),:4])==ref
    else:
        assert len(set(digest.values()))==len(names)==(240 if key=='pair' else 180)
        labels=[int(s)%(3 if key=='pair' else 9) for s in names]
    a={c:np.stack([idx[c,s] for s in names]) for c in sorted(cases)}
    for v in a.values():
        assert (v[:,:,2:3]==v[:,:1,2:3]).all()
    return a,labels

def analyse(key,selected,group='all'):
    data,labels=load(key,selected)
    if group in ['fast','slow']:
        mask=np.array(labels)==group
        data={c:a[mask] for c,a in data.items()}
        labels=list(np.array(labels)[mask])
    n=len(labels)
    w=stats.weights(labels) if group=='all' else np.ones((1,n))
    perf={}
    totals={}
    for case,a in data.items():
        total=(w@a.reshape(n,-1)).reshape(len(w),len(TAGS),5)
        totals[case]=total
        perf[case]=stats.f(total)
    for case,score in perf.items():
        for k,tag in enumerate(TAGS):
            v=totals[case]
            t,p,g,b,e=v[0,k]
            row=dict(key=key,group=group,case=case,model=tag,tp=t,fp=p-t,gt=g,empty_fp=b,empty=e,f1=score[0,k])
            fp=v[:,:,1]-v[:,:,0]
            tests=dict(base=score[:,k]-score[:,0],still=score[:,k]-score[:,1],
                       extraFP=fp[:,k]-fp[:,0],extraBlank=v[:,k,3]-v[:,0,3])
            if key!='dev':
                tests['loss']=perf['zero'][:,k]-score[:,k]
                tests['vs4']=score[:,k]-perf['both'][:,k]
                tests['loss_saved']=perf['zero'][:,1]-score[:,1]-tests['loss']
            for name,values in tests.items():
                row[name]=values[0]
                if group=='all':
                    _,row[name+'_lo'],row[name+'_hi']=interval(values)
            yield row

if __name__=='__main__':
    allfolds=list(range(3))
    for key in ['dev','pair','dense']:
        rows=list(analyse(key,allfolds))
        f.save(key+'_summary',rows)
        parts=[r for j in allfolds for r in analyse(key,[j],str(j))]
        if key=='dev':
            for group in ['fast','slow']:
                parts+=list(analyse(key,allfolds,group))
        f.save(key+'_groups',parts)
        print(key,len(rows),flush=True)
