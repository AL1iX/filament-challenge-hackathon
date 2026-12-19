"""Cross-fit Track A and a correction head with fold-matched Track B weights."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import tifffile
import torch

from detect10 import Fusion, load_fusion, predict, infer_maps
from cuda_unet import objective as segmentation
from detect_heatmap import FIELDS, load_net, records
from evaluate_hard import subsets
from ground_truth import write_csv
from heatmap import normalize, peaks
from metrics import load, evaluate
from oof import BASE, partitions
from repeat8 import metadata, source
from train_balanced import prepare
from train_heatmap import DATA, REF, batch, counts, data_for_training, objective, read_raw, save

EPOCHS = 36
STEPS = 40


def verify_split(train,held,dev,validation):
    if (len(train)!=36 or len(held)!=9 or len(dev)!=45 or len(validation)!=9
            or set(train)&set(held) or set(dev)&set(validation)
            or set(train)|set(held)!=set(dev)):
        raise ValueError("Invalid record split")


def audit(run):
    parent = source(run)
    dev,val = metadata("development"),metadata("validation")
    rows = []
    for i,held in enumerate(partitions()):
        train = [n for n in dev if n not in held]
        verify_split(train,held,dev,val)
        path = parent/"report"/f"fold-{i}.pt"
        base = torch.load(path,weights_only=True,map_location="cpu")
        last = torch.load(parent/"work"/str(i)/"frames-3/last.pt",weights_only=True,map_location="cpu")
        cfg = last["config"]
        if (base["held"]!=held or base["fold"]!=i or base["epoch"]!=64
                or cfg["experiment"]!="oof" or cfg.get("fold",2)!=i or cfg["seed"]!=7123+i
                or len(last["log"])!=64 or any(r["calibration_f1"] is not None for r in last["log"])
                or any(not torch.equal(last["weights"][k],v) for k,v in base["weights"].items())):
            raise ValueError(f"Unverified B initialization for fold {i}")
        rows.append(dict(fold=i,train=train,held=held,b_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         seed=10031+i,epochs=EPOCHS,steps=STEPS,a_init="random"))
    (run/"report/splits.json").write_text(json.dumps(rows,indent=2))
    print("Checked all five fixed B checkpoints against last epoch; 45 development, 9 validation")


def fit(run,i):
    report = run/"report"
    info = json.loads((report/"splits.json").read_text())[i]
    held = info["held"]
    if held!=partitions()[i]:
        raise ValueError("Fold drift")
    path = source(run)/"report"/f"fold-{i}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=info["b_sha256"]:
        raise ValueError("B checkpoint changed")
    weights = torch.load(path,map_location="cpu",weights_only=True)["weights"]
    work = run/"work"/str(i)
    work.mkdir(parents=True,exist_ok=True)
    data = data_for_training(DATA,"cuda",True,i,held)
    if set(data[-2])!=set(held) or len(data[0])!=36:
        raise ValueError("Incorrect training data")
    pools = prepare(data,i,held)
    rng = np.random.default_rng(info["seed"])
    torch.manual_seed(info["seed"])
    net = Fusion()
    net.b.load_state_dict(weights)
    net.to("cuda",memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=.0017,weight_decay=.0001,fused=True)
    scaler = torch.amp.GradScaler("cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00008)
    last = work/"last.pt"
    log = []
    if last.exists():
        state = torch.load(last,weights_only=True,map_location="cpu")
        if state["info"]!=info:
            raise ValueError("Resume mismatch")
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["numpy"]
        torch.cuda.set_rng_state(state["cuda"])
        log = state["log"]
    for epoch in range(len(log)+1,EPOCHS+1):
        start = time.monotonic()
        losses = []
        for _ in range(STEPS):
            x,y,mask = batch(data,5,rng,True,pools)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                heat,_,seg = net(x)
                det = objective(heat,y)
                aux = segmentation(seg,mask)
                loss = det+.8*aux
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(torch.stack([det.detach(),aux.detach()]))
        schedule.step()
        d,a = torch.stack(losses).mean(0).tolist()
        if not np.isfinite(d+a):
            raise ValueError("Nonfinite loss")
        log.append(dict(epoch=epoch,det=d,seg=a,seconds=round(time.monotonic()-start,2)))
        save(dict(weights=net.state_dict(),opt=opt.state_dict(),schedule=schedule.state_dict(),
                  scaler=scaler.state_dict(),numpy=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),
                  info=info,log=log),last)
        write_csv(report/f"training-{i}.csv",list(log[0]),log)
        if epoch==1 or epoch%4==0:
            print(log[-1],flush=True)
    if any(not torch.equal(v.cpu(),weights[k]) for k,v in net.b.state_dict().items()):
        raise ValueError("B parameters or running statistics changed")
    save(dict(weights=net.state_dict(),info=info),report/f"fusion-{i}.pt")
    for name in held:
        maps = predict(net,data[-2][name])
        if not torch.isfinite(maps).all():
            raise ValueError(name)
        save(maps.half().cpu(),work/f"{name}.pt")
        print("OOF",name,flush=True)


def calibrate(run):
    report = run/"report"
    truth,_ = load(REF/"development",REF/"development/points.csv")
    tables = {"fusion":{},"b-only":{}}
    masks = []
    for i,held in enumerate(partitions()):
        for name in held:
            maps = torch.load(run/"work"/str(i)/f"{name}.pt",weights_only=True).cuda().float()
            for j,key in enumerate(tables):
                frames = peaks(maps[j],.2,1)
                tables[key].update({(name,t):rows for t,rows in enumerate(frames)})
            with zipfile.ZipFile(DATA/f"{name}.zip") as z:
                gt = tifffile.imread(io.BytesIO(z.read(name+"/mask.tif")))>0
            pred = maps[2].cpu().numpy()>=.5
            masks.append(dict(record=name,fold=i,intersection=int((gt&pred).sum()),
                              target=int(gt.sum()),pred=int(pred.sum())))
    write_csv(report/"masks.csv",list(masks[0]),masks)
    grid,cfg = [],{}
    for key,table in tables.items():
        if table.keys()!=truth.keys():
            raise ValueError("Incomplete OOF maps")
        scores = counts(truth,table,np.arange(.25,.751,.01).round(2))
        grid.extend(dict(method=key,threshold=t,f1=f) for t,f in scores)
        threshold,score = max(scores,key=lambda s:s[1])
        cfg[key] = dict(threshold=threshold,views=4)
        print(key,threshold,score)
        write_csv(report/f"development_{key}.csv",FIELDS,
                  (dict(r,frame=t) for (name,t),fr in sorted(table.items())
                   for r in records(name,[fr],threshold)))
    cfg["fusion-blend"] = dict(threshold=.25*cfg["fusion"]["threshold"]+.75*.45,adaptive=.75)
    write_csv(report/"grid.csv",list(grid[0]),grid)
    (report/"config.json").write_text(json.dumps(cfg,indent=2))


def validation(run):
    report = run/"report"
    cfg = json.loads((report/"config.json").read_text())
    nets = [load_fusion(report/f"fusion-{i}.pt","cuda") for i in range(5)]
    adaptive = load_net(BASE/"frames-3.pt","cuda")
    results = {k:[] for k in cfg}
    for name in metadata("validation"):
        stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
        for key,prob in infer_maps(nets,stack,adaptive).items():
            th = cfg[key]["threshold"]
            results[key].extend(records(name,peaks(prob,th,1),th))
        print(name,flush=True)
    shutil.copyfile(REF.parent/"repeat/validation_repeat-blend.csv",report/"validation_repeat-blend.csv")
    totals,hard = [],[]
    for key in [*cfg,"adaptive-3","repeat-blend"]:
        path = BASE/"validation.csv" if key=="adaptive-3" else report/f"validation_{key}.csv"
        if key in cfg:
            write_csv(path,FIELDS,results[key])
        truth,pred = load(REF/"validation",path)
        hard.append(dict(method=key,**subsets(truth,pred)))
        for r in (2,3,5):
            total,by_record,_ = evaluate(truth,pred,r)
            totals.append(dict(method=key,**total))
            if r==3:
                write_csv(report/f"records_{key}.csv",list(by_record[0]),by_record)
                print(key,total,flush=True)
    write_csv(report/"all.csv",list(totals[0]),totals)
    write_csv(report/"hard.csv",list(hard[0]),hard)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    actions = dict(audit=audit,calibrate=calibrate,validation=validation)
    p.add_argument("--stage",choices=[*actions,*map(str,range(5))],required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),flush=True)
    if args.stage in actions:
        actions[args.stage](args.run)
    else:
        fit(args.run,int(args.stage))

