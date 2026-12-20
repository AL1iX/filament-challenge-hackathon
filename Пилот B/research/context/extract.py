"""Development only. Inputs: fold membership, cached detector outputs, stack.tif."""
import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
import tifffile
import torch

from support import checks, support

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
LAGS = (1,2,4)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with (HERE/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def proposals(name,lags=LAGS):
    by_frame = defaultdict(list)
    for r in read(B/'прогоны/encounters-v1'/(name+'.csv')):
        t,h = int(r['frame']),int(r['lag'])
        if 4<=t<=25 and h in lags and float(r['score'])>=.47:
            by_frame[t].append((h,float(r['x']),float(r['y']),float(r['score'])))
    anchors,candidates = [],[]
    for t,points in sorted(by_frame.items()):
        xy = np.array([p[1:3] for p in points])
        n,labels = connected_components(cdist(xy,xy)<=6,directed=False)
        for group in range(n):
            sel = np.flatnonzero(labels==group)
            x,y = xy[sel].mean(0)
            row = dict(record=name,t=t,group=group,x=x,y=y)
            anchors.append(row)
        for i,(h,x,y,confidence) in enumerate(points):
            candidates.append(dict(record=name,t=t,group=labels[i],x=x,y=y,lag=h,score=confidence))
    return anchors,candidates


def main():
    checks()
    names = sorted({r['record'] for r in read(B/'результаты/repeat/folds.csv')})
    allowed = sorted(r['id'] for r in read(B.parent/'Пилот A/configs/synthetic_split.csv')
                     if r['split']=='development')
    assert names==allowed and len(names)==45
    anchors,candidates = [],[]
    for name in names:
        groups,points = proposals(name)
        queries = groups+points
        if not queries:
            continue
        with zipfile.ZipFile(B.parent/'Датасеты/filament-synth-0.1'/(name+'.zip')) as z:
            stack = tifffile.imread(io.BytesIO(z.read(name+'/stack.tif')))
        stack = torch.as_tensor(stack.astype(np.float32),device='cuda')
        for start in range(0,len(queries),256):
            chunk = queries[start:start+256]
            t = torch.tensor([r['t'] for r in chunk],device='cuda')
            xy = torch.tensor([[r['x'],r['y']] for r in chunk],dtype=torch.float32,device='cuda')
            s,c,axes = support(stack,t,xy)
            for r,sv,cv,angles in zip(chunk,s.tolist(),c.tolist(),axes.tolist()):
                r.update(axis1=15*angles[0],axis2=15*angles[1])
                for key,vals in [('H8',sv),('NCC',cv)]:
                    for h,v in zip(LAGS,vals):
                        r[key+str(h)] = v
                    if 'lag' not in r:
                        r[key+'_pick'] = LAGS[np.argmax(vals)]
                        r[key+'_pair'] = LAGS[np.argmax(vals[:2])]
        anchors.extend(groups)
        candidates.extend(points)
    assert len(candidates)==7029
    save('choices',anchors)
    save('candidates',candidates)
    print(torch.cuda.get_device_name(),len(anchors),len(candidates))


if __name__=='__main__':
    main()
