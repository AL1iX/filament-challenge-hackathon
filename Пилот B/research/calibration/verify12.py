from pathlib import Path
import csv, collections, zipfile, xml.etree.ElementTree as ET
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
totals=collections.defaultdict(collections.Counter)
held=collections.defaultdict(collections.Counter)
for path in root.glob('counts-*.csv'):
    for r in read(path):
        g,t,p=map(int,(r['gt'],r['tp'],r['pred']))
        key=r['source'],r['mode'],r['tag']
        v=dict(tp=t,fp=p-t,gt=g,empty=int(not g),hit_empty=int(not g and p>0),fp_empty=0 if g else p)
        totals[key].update(v)
        if key[:2]==('dev','fixed') and r['fold']=='0':
            held[key[2]].update(v)
assert len(totals)==36
for r in read('summary.csv'):
    a=totals.pop((r['source'],r['cut'],r['tag']))
    assert all(int(r[k])==a[k] for k in a)
    assert abs(float(r['f1'])-200*a['tp']/(a['tp']+a['fp']+a['gt']))<1e-8
assert not totals
for r in read('../replication/held_summary.csv'):
    if r['arch']=='point' and r['tag'] in held:
        a=held.pop(r['tag'])
        assert all(int(r[k])==a[k] for k in ['tp','fp','gt']) and a['fp_empty']==int(r['empty_fp'])
assert not held
print('36 totals OK, 17.9 OK',collections.Counter(r['events'] for r in read('thresholds.csv')))
with zipfile.ZipFile(root/'talk/Track_B_2.pptx') as z:
    assert z.testzip() is None
    for i in range(1,11):
        n=ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{i}.xml'))
        assert len(''.join(n.itertext()))>80
print('10 notes OK')
