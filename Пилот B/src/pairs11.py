"""Cross-fit local multiplicity and offsets using saved stage 9 candidates."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from cache6 import targets
from detect11 import PairNet, BASELINE, MINIMUM, patches, vote, load_pair, decode
from detect_heatmap import FIELDS, records
from evaluate_hard import subsets
from ground_truth import write_csv
from heatmap import normalize
from metrics import load, evaluate, match
from oof import partitions
from repeat8 import metadata, source, BASE, REF, DATA, read_raw
from train6 import augment
from train_heatmap import save

EPOCHS = 28
SHAPE = (30,512,512)


def labels(y):
    d = y.norm(dim=-1).sort(1).values
    return (d[:,0]<=3.5).long()+(d[:,1]<=4.5).long()*(d[:,0]<=3.5).long()


def regression(single,pair,y,k):
    # Sorting after the random crop also keeps singleton targets consistent.
    ordered = y.gather(1,y.norm(dim=-1).argsort(1)[:,:,None].expand_as(y))
    one = F.smooth_l1_loss(single,ordered[:,0],reduction="none").sum(1)
    def cost(p):
        return F.smooth_l1_loss(p,ordered,reduction="none").sum((1,2))
    two = torch.minimum(cost(pair),cost(pair.flip(1)))
    return ((k==1)*one+(k==2)*two).sum()/k.sum().clamp_min(1)


def midpoints(truth,name):
    extra = []
    for t in range(SHAPE[0]):
        pts = np.asarray(truth[name,t]).reshape(-1,2)
        for i,j in zip(*np.where(np.triu(cdist(pts,pts)<=5,1))):
            x,y = (pts[i]+pts[j])/2
            extra.append((t,x,y,-1.))
    return np.asarray(extra,dtype=float).reshape(-1,4)


def get_table(run,name,method):
    with np.load(source(run)/"work"/f"{name}.npz") as f:
        rows = f[method]
    return rows[rows[:,3]>=MINIMUM]


def cache(run):
    report = run/"report"
    work = run/"work"
    work.mkdir(exist_ok=True)
    truth,_ = load(REF/"development",REF/"development/points.csv")
    stats = []
    with (source(source(run))/"report/folds.csv").open() as f:
        manifest = list(csv.DictReader(f))
    for fold,held in enumerate(partitions()):
        for name in held:
            reps = [int(r["repeat"]) for r in manifest if r["record"]==name]
            if sorted(reps)!=[0,1,2]:
                raise ValueError(f"Incomplete source OOF for {name}")
            table = get_table(run,name,"repeat")
            n = len(table)
            table = np.concatenate([table,midpoints(truth,name)])
            stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
            x = patches(stack,table)
            y = torch.from_numpy(targets(table,truth,name))
            k = labels(y[:n]).bincount(minlength=3)
            stats.append(dict(record=name,fold=fold,negative=int(k[0]),single=int(k[1]),
                              pair=int(k[2]),extra=len(table)-n))
            save((x.cpu(),torch.from_numpy(table),y),work/f"{name}.pt")
    write_csv(report/"training_data.csv",list(stats[0]),stats)


def train(run,fold):
    seed = 11370+fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    report = run/"report"
    names = list(metadata("development"))
    held = partitions()[fold]
    train_names = [n for n in names if n not in held]
    if len(train_names)!=36 or set(train_names)&set(held):
        raise ValueError("Fold overlap")
    def read(name):
        return torch.load(run/"work"/f"{name}.pt",weights_only=True)
    x,table,y = [torch.cat(a).cuda() for a in zip(*(read(n) for n in train_names))]
    k = labels(y)
    real = table[:,3]>=MINIMUM
    pools = [(torch.where(mask)[0],size) for mask,size in [
        ((k==0)&(table[:,3]>=.44),32),((k==0)&real,16),((k==1)&real,52),
        ((k==2)&real,16),((k==2)&~real,12)]]
    print(fold,[(len(p),size) for p,size in pools],flush=True)
    model = PairNet().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,.00005)
    scaler = torch.amp.GradScaler("cuda")
    log = []
    for epoch in range(1,EPOCHS+1):
        losslog = []
        for _ in range(60):
            idx = torch.cat([pool[torch.randint(len(pool),(size,),device="cuda")] for pool,size in pools])
            a,b = augment(x[idx],y[idx])
            count = labels(b)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits,single,pair = model(a)
                ce = F.cross_entropy(logits,count)
                reg = regression(single,pair,b,count)
                loss = ce+.3*reg
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losslog.append(torch.stack([ce.detach(),reg.detach()]))
        schedule.step()
        c,r = torch.stack(losslog).mean(0).tolist()
        if not np.isfinite(c+r):
            raise ValueError("Nonfinite loss")
        log.append(dict(epoch=epoch,classification=c,offset=r))
        if epoch%7==0:
            print(log[-1],flush=True)
    write_csv(report/f"log-{fold}.csv",list(log[0]),log)
    save(dict(weights=model.state_dict(),seed=seed,train=train_names,held=held,epochs=EPOCHS),
         report/f"pair-{fold}.pt")
    model.eval()
    for name in held:
        xx,rows,_ = read(name)
        keep = rows[:,3]>=MINIMUM
        result = vote([model],xx[keep].cuda())
        np.savez(run/"work"/f"{name}.npz",table=rows[keep].numpy(),prob=result[0],
                 single=result[1],pair=result[2])


def decode_set(data,threshold,config):
    pred,actions = {},[]
    for name,(table,prob,single,pair) in data.items():
        frames,events = decode(table,prob,single,pair,SHAPE,threshold,**config)
        for t,frame in enumerate(frames):
            pred[name,t] = frame
        for t,i,action in events:
            actions.append(dict(record=name,frame=t,x=table[i,1],y=table[i,2],
                                probability=prob[i,2],action=action))
    return pred,actions


def write_predictions(path,pred):
    write_csv(path,FIELDS,(dict(r,frame=t) for (name,t),fr in sorted(pred.items())
                           for r in records(name,[fr],0.)))


def stage8(run):
    parent = source(source(run))/"report"
    return parent,json.loads((parent/"config.json").read_text())


def verify_original(pred,reference):
    if pred.keys()!=reference.keys():
        raise ValueError("Missing frames")
    for key,rows in pred.items():
        a = sorted(map(tuple,rows[:,:2]))
        b = sorted(reference[key])
        if len(a)!=len(b) or not np.allclose(a,b,rtol=0,atol=1e-4):
            raise ValueError(f"Different baseline: {key}")


def calibrate(run):
    report = run/"report"
    parent,cfg = stage8(run)
    threshold = cfg["repeat"]["threshold"]
    data = {}
    for name in metadata("development"):
        with np.load(run/"work"/f"{name}.npz") as f:
            data[name] = tuple(f[k] for k in ("table","prob","single","pair"))
        if not np.array_equal(data[name][0],get_table(run,name,"repeat")):
            raise ValueError("Synthetic training anchors in calibration")
    truth,base = load(REF/"development",parent/"development_repeat.csv")
    verify_original(decode_set(data,threshold,{})[0],base)
    grid = []
    def score(method,c):
        predictions,events = decode_set(data,threshold,c)
        tp = sum(len(match(truth[k],v[:,:2],3)) for k,v in predictions.items())
        n = sum(map(len,predictions.values()))
        gt = sum(map(len,truth.values()))
        f1 = 2*tp/(n+gt)
        grid.append(dict(method=method,config=json.dumps(c),tp=tp,fp=n-tp,fn=gt-tp,
                         splits=sum(a["action"]=="split" for a in events),f1=f1))
        return f1
    control = score("control",{})
    out = {}
    splits = [dict(cut=cut,mode=mode) for cut in (.95,.85,.75,.65,.55,.45,.35,.25,.15,.10,.05)
              for mode in ("replace","append")]
    rescoring = [dict(weight=w,bias=b,move=m) for w in (.06,.14,.20)
                 for b in (-.02,0.,.02) for m in (0.,.35)]
    for key,options in [("pairs",splits),("rescore",rescoring)]:
        out[key] = max(options,key=lambda c:score(key,c))
    out["joint"] = max([dict(out["rescore"],**c) for c in splits],key=lambda c:score("joint",c))
    # Diagnostic only: maximize recall within a 0.5 percentage point OOF F1 budget.
    eligible = [r for r in grid if r["method"]=="pairs" and r["f1"]>=control-.005]
    best = max(eligible,key=lambda r:(r["tp"],r["f1"]),default=None)
    out["sensitive"] = json.loads(best["config"]) if best else {}
    score("sensitive",out["sensitive"])
    for key,c in out.items():
        pred,_ = decode_set(data,threshold,c)
        write_predictions(report/f"development_{key}.csv",pred)
        print(key,c,flush=True)
    write_csv(report/"grid.csv",list(grid[0]),grid)
    (report/"config.json").write_text(json.dumps(out,indent=2))


def measure(truth,pred):
    found,close,duplicates = set(),set(),0
    for key,pts in truth.items():
        rows = pred[key]
        pairs = match(pts,rows,3)
        used = {j for _,j,_ in pairs}
        for i,_,_ in pairs:
            found.add((*key,i))
            if any(j!=i and np.linalg.norm(np.subtract(pts[i],q))<=5 for j,q in enumerate(pts)):
                close.add((*key,i))
        if pts:
            for j,q in enumerate(rows):
                if j not in used and np.linalg.norm(np.asarray(pts)-q,axis=1).min()<=3:
                    duplicates+=1
    return found,close,duplicates


def validation(run):
    report = run/"report"
    parent,cfg = stage8(run)
    threshold = cfg[BASELINE]["threshold"]
    selected = json.loads((report/"config.json").read_text())
    models = [load_pair(report/f"pair-{i}.pt","cuda") for i in range(5)]
    data = {}
    for name in metadata("validation"):
        table = get_table(run,name,BASELINE)
        stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
        data[name] = (table,*vote(models,patches(stack,table)))
    path = report/f"validation_{BASELINE}.csv"
    shutil.copyfile(parent/path.name,path)
    truth,base = load(REF/"validation",path)
    verify_original(decode_set(data,threshold,{})[0],base)
    candidates = []
    for name,(table,prob,single,pair) in data.items():
        for i,(t,x,y,s) in enumerate(table):
            candidates.append(dict(record=name,frame=int(t),x=x,y=y,score=s,
                                   p0=prob[i,0],p1=prob[i,1],p2=prob[i,2],
                                   dx1=pair[i,0,0],dy1=pair[i,0,1],dx2=pair[i,1,0],dy2=pair[i,1,1]))
    write_csv(report/"candidates.csv",list(candidates[0]),candidates)
    before,near,_ = measure(truth,base)
    totals,changes,actions = [],[],[]
    for key in [BASELINE,"adaptive-3",*selected]:
        path = BASE/"validation.csv" if key=="adaptive-3" else report/f"validation_{key}.csv"
        events = []
        if key in selected:
            pred,events = decode_set(data,threshold,selected[key])
            write_predictions(path,pred)
            actions.extend(dict(method=key,**a) for a in events)
        truth,pred = load(REF/"validation",path)
        found,close,duplicates = measure(truth,pred)
        cnt = Counter(a["action"] for a in events)
        changes.append(dict(method=key,gained=len(found-before),lost=len(before-found),
                            close_gained=len(close-near),close_lost=len(near-close),
                            duplicates=duplicates,splits=cnt["split"],occupied=cnt["occupied"],
                            suppressed=cnt["suppressed"],**subsets(truth,pred)))
        for r in (2,3,5):
            total,by_record,_ = evaluate(truth,pred,r)
            totals.append(dict(method=key,**total))
            if r==3:
                write_csv(report/f"records_{key}.csv",list(by_record[0]),by_record)
                print(key,total,flush=True)
    write_csv(report/"all.csv",list(totals[0]),totals)
    write_csv(report/"changes.csv",list(changes[0]),changes)
    write_csv(report/"actions.csv",["method","record","frame","x","y","probability","action"],actions)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    actions = dict(cache=cache,calibrate=calibrate,validation=validation)
    p.add_argument("--stage",choices=[*actions,*map(str,range(5))],required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),flush=True)
    if args.stage in actions:
        actions[args.stage](args.run)
    else:
        train(args.run,int(args.stage))

