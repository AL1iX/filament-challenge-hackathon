"""Recompute study metrics offline. No external weights, raw images or Git needed."""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
EV = HERE.parent / 'evaluation'
sys.path.insert(0,str(EV))
from metrics import load, evaluate


def rows(name):
    with (HERE/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def positions(records):
    return Counter((r['record'],int(r['frame']),float(r['x']),float(r['y'])) for r in records)


def compare():
    truth, static = load(EV/'reference', EV/'validation.csv')
    check(len(truth)==270 and sum(map(len,truth.values()))==632,'validation')
    names={k[0] for k in truth}
    protocol=json.loads((HERE/'denis-fusion-results/protocol.json').read_text())
    check(set(protocol['validation'])==names,'split')
    check(max(protocol['candidates'],key=protocol['development_scores'].get)==protocol['chosen']=='filtered_gap','selection')
    base=positions(rows(EV/'validation.csv'))
    expected={'static':(422,140,210),'denis':(278,742,354),'filtered_gap':(409,128,223),'rescue':(426,152,206)}
    print('B: method, F1 (%) at 2/3/5 px, TP/FP/FN at 3 px')
    for folder, methods in [('fusion',['static','denis','filtered_gap']), ('rescue',['static','rescue'])]:
        raw=rows('denis-'+folder+'-results/predictions.csv')
        for method in methods:
            coord=positions([r for r in raw if r['method']==method and r['record'] in names])
            pred={k:[] for k in truth}
            for r,t,x,y in coord.elements():
                pred[r,t].append((x,y))
            if method=='static':
                check(coord==base,'Static differs')
            if method=='rescue':
                added=positions([r for r in rows('denis-rescue-results/candidates.csv') if int(r['accepted'])])
                check(coord==base+added and sum(added.values())==16,'rescue')
            out=[evaluate(truth,pred,r)[0] for r in (2,3,5)]
            counts=tuple(out[1][k] for k in ('tp','fp','fn'))
            check(counts==expected[method],method)
            print(method,*[round(100*m['f1'],4) for m in out],counts)


def masks():
    print('A: method, mean Dice (%), missed/gaps/joined, TP/FP/FN pixels')
    for prefix, methods in [('edge',['egor','ridge50_prior','edge80']),('axis',['bright100','axis100'])]:
        records=rows('denis-'+prefix+'-results/records.csv')
        for m in methods:
            part=[r for r in records if r['split']=='validation' and r['method']==m]
            check(len(part)==len(set(r['record'] for r in part))==9,m)
            for r in part:
                t,p,h=[int(r[k]) for k in ('tp','fp','fn')]
                check(math.isclose(float(r['dice']),2*t/(2*t+p+h)),m)
            print(m,round(100*mean(float(r['dice']) for r in part),6),
                  *[sum(int(r[k]) for r in part) for k in ('axes_missed','axes_with_gaps','pairs_joined','tp','fp','fn')])
    changes=rows('denis-gap-examples/changes.csv')
    check([sum(int(r[k]) for r in changes) for k in ('kept_true','kept_false')]==[4,5],'changes')
    print('A: axis controls, bridges/axis/axis100')
    for kind in ['continuous','dim_center','parallel','separate_ends']:
        part=[r for r in rows('denis-axis-controls/controls.csv') if r['kind']==kind]
        check(len(part)==100,kind)
        print(kind,*[sum(int(r[k]) for r in part) for k in ('bridges','axis','axis100')])


def pairing():
    data=[r for r in rows('track-c-adaptive-results/pairings-by-crossing.csv') if r['split']=='validation']
    counts=Counter((r['bend_correct'],r['temporal_correct']) for r in data)
    check(counts=={('1','1'):277,('0','0'):116,('1','0'):5,('0','1'):5,('',''):229},'pairing')
    print('C: bend x temporal',counts)
    print('ABC: 48 fragments',Counter(r['pred_mask_b_points'] for r in rows('track-abc-results/pairing.csv')))


def motion():
    data=rows('time.csv')
    def score(m,h):
        part=[r for r in data if r['mode']=='shared' and int(r['m'])==m and int(r['h'])==h]
        check(len(part)==len({r['scene'] for r in part})==207,'temporal scenes')
        return 200*sum(int(r['tp']) for r in part)/sum(int(r['gt'])+int(r['pred']) for r in part)
    delta=score(2,1)-score(2,4)-score(1,1)+score(1,4)
    check(math.isclose(delta,float(rows('effects.csv')[0]['value'])),'contrast')
    print('207 scenes, difference of losses (pp)',round(delta,5))


if __name__=='__main__':
    compare()
    masks()
    pairing()
    motion()
