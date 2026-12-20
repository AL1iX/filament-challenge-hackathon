"""Record-wise calibration on four development sequences, then a single locked validation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
from itertools import islice
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw
import torch

from denis_inputs import inputs, DEV, VAL, ROOT
from denis_edge import (CUTS, CHANNELS, SEED, edge_features, extend, fit, probabilities,
                        save_model, load_model)
from diagnostics import isolated_axes, nearby_pairs
from evaluate_pilot import score
from ridge_ablation import write_rows, dice

FIELDS = ("tp","fp","fn","axes_missed","axes_with_gaps","pairs_joined")
HISTORY = ROOT/"docs/experiments/denis-mask-results/records.csv"


def panel(path, rec, t, raw, base, truth, result, center):
    width, factor = 42, 6
    size = width * factor
    y,x = np.clip(np.asarray(center)-width//2,0,np.asarray(base.shape)-width)
    box = np.s_[y:y+width,x:x+width]
    a,b = np.percentile(raw,(10,99.9))
    gray = np.uint8(np.clip((raw[box].astype(float)-a)/max(b-a,1),0,1)*255)
    original = np.repeat(gray[...,None],3,axis=-1)
    canvas = Image.new("RGB",(4*(size+4),size+58),"#121926")
    draw = ImageDraw.Draw(canvas)
    draw.text((8,6),f"{rec}   frame {t:02}   x={x}, y={y}   |   green: correct additions   orange: background",fill="white")
    for j,(title,mask) in enumerate((("Raw",None),("Reference",truth),("Egor",base),("Egor + edge",result))):
        tile = original.copy()
        if mask is not None:
            tile[mask[box]] = (120,181,255)
        if j==3:
            add = (result & ~base)[box]
            tile[add & truth[box]] = (36,255,140)
            tile[add & ~truth[box]] = (255,132,27)
        offset = (size+4)*j
        canvas.paste(Image.fromarray(tile).resize((size,size),Image.Resampling.NEAREST),(offset,24))
        draw.text((offset+7,size+33),title,fill="white")
    canvas.save(path)


def prepare(item):
    group,rec,raw,truth,curves,egor,committee = item
    frames = []
    for frame,ref,mask,other in zip(raw,truth,egor,committee):
        coords,x = edge_features(frame,mask,other)
        frames.append((coords,x,ref[coords]))
    return frames


def evaluate(item,frames,params,cuts,output,examples,changes):
    group,rec,raw,truth,curves,egor,committee = item
    totals = defaultdict(Counter)
    for t,((coords,x,_),base,ref) in enumerate(zip(frames,egor,truth)):
        axes = list(isolated_axes(curves.get(t,[]),ref.shape))
        pairs = list(nearby_pairs(ref))
        scores = probabilities(params,x)
        options = dict(egor=base, notch=extend(base,coords,x[:,0]>=1))
        for cut in cuts:
            options[f"edge{round(100*cut)}"] = extend(base,coords,scores>=cut)
        for method,mask in options.items():
            counts,states = score(mask,ref,axes,pairs)
            totals[method].update(counts)
            if method == "egor":
                original = states
            if not method.startswith("edge"):
                continue
            if np.any(base & ~mask):
                raise ValueError("Non-additive result")
            if group != "validation":
                continue
            for i,(before,after) in enumerate(zip(original,states)):
                if before == after:
                    continue
                axis = axes[i]
                added = axis[(mask & ~base)[tuple(axis.T)]]
                center = added[len(added)//2]
                key = "repair" if after=="axes_without_internal_gap" else "new-gap"
                filename = f"{key}-{rec}-{t:02}-{i}.png"
                panel(output/filename,rec,t,raw[t],base,ref,mask,center)
                changes.append(dict(record=rec,frame=t,axis_index=i,before=before,after=after,
                                    y=center[0],x=center[1],file=filename))
            for key,area in (("hit",ref),("false",~ref)):
                yy,xx = np.nonzero(mask & ~base & area)
                if not len(yy):
                    continue
                block,n = Counter(zip(yy//30,xx//30)).most_common(1)[0]
                if n>examples.get(key,(0,))[0]:
                    examples[key] = (n,rec,t)
                    panel(output/(key+".png"),rec,t,raw[t],base,ref,mask,np.array(block)*30+15)
    return [dict(split=group,record=rec,method=method,dice=dice(c),
                 **{k:c[k] for k in FIELDS}) for method,c in totals.items()]


def summarize(rows,group):
    out = []
    for method in dict.fromkeys(r["method"] for r in rows if r["split"]==group):
        part = [r for r in rows if r["split"]==group and r["method"]==method]
        if tuple(r["record"] for r in part) != (DEV if group=="development" else VAL):
            raise ValueError("Wrong set of records")
        out.append(dict(split=group,method=method,dice=mean(r["dice"] for r in part),
                        **{k:sum(r[k] for r in part) for k in FIELDS}))
    return out


def run(output):
    torch.set_num_threads(CHANNELS)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    data = iter(inputs())
    dev = list(islice(data,len(DEV)))
    features = [prepare(item) for item in dev]
    results, examples, changes = [], {}, []
    for i,item in enumerate(dev):
        params = fit([f for j,f in enumerate(features) if i!=j])
        results.extend(evaluate(item,features[i],params,CUTS,output,examples,changes))
        print("out-of-fold",item[1],flush=True)
    cv = summarize(results,"development")
    base = cv[0]
    # Prefer changes without increased joins/gaps. Rank by mean Dice, stricter cut on ties.
    choices = [r for r in cv if r["method"].startswith("edge")]
    def key(r):
        return (r["pairs_joined"]<=base["pairs_joined"] and r["axes_with_gaps"]<=base["axes_with_gaps"],
                r["dice"],r["method"])
    chosen = max(choices,key=key)["method"]
    cut = int(chosen[4:])/100
    print(cv,chosen,flush=True)
    write_rows(output/"development.csv",cv)
    save_model(fit(features),cut,output/"edge.json")
    params,cut = load_model(output/"edge.json")
    protocol = dict(seed=SEED,training=DEV,validation=VAL,cutoffs=CUTS,selected=chosen,
                    criterion="prefer no increase in joins or gaps vs Egor, then highest OOF mean Dice, then higher cutoff",
                    torch=torch.__version__,numpy=np.__version__,features=58)
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    del dev,features
    for item in data:
        results.extend(evaluate(item,prepare(item),params,[cut],output,examples,changes))
        print(item[1],[(r["method"],round(r["dice"],6)) for r in results[-3:]],flush=True)
    with HISTORY.open(encoding="utf-8-sig",newline="") as file:
        old = list(csv.DictReader(file))
    for r in old:
        if r["method"]=="egor":
            current, = [v for v in results if v["method"]=="egor" and v["record"]==r["record"]]
            if any(current[k]!=int(r[k]) for k in FIELDS):
                raise ValueError(f"Different baseline: {r['record']}")
        elif r["method"]=="ridge50":
            results.append(dict(split=r["split"],record=r["record"],method="ridge50_prior",
                                dice=float(r["dice"]),**{k:int(r[k]) for k in FIELDS}))
    summary = summarize(results,"development")+summarize(results,"validation")
    write_rows(output/"records.csv",results)
    write_rows(output/"summary.csv",summary)
    if changes:
        write_rows(output/"axis-changes.csv",changes)
    def series(method):
        return np.array([r["dice"] for r in results if r["method"]==method and r["split"]=="validation"])
    draw = np.random.default_rng(SEED).integers(0,len(VAL),(20000,len(VAL)))
    paired = []
    for other in ("egor","ridge50_prior","notch"):
        delta = 100*(series(chosen)-series(other))
        lo,hi = np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
        paired.append(dict(selected=chosen,vs=other,mean_pp=delta.mean(),lower_pp=lo,upper_pp=hi,
                           wins=int((delta>0).sum()),losses=int((delta<0).sum())))
    write_rows(output/"paired.csv",paired)
    print(summary[-4:],paired,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
