"""One-time local freeze of confirmatory settings after the pilot."""
from detector import BASE,HERE,SEED,COUNT,CONFIRM,json,read,digest
assert CONFIRM
assert all(x['passed']=='1' for x in read(BASE/'domain.csv'))
env=json.loads((BASE/'environment.json').read_text())
env.update(seed=SEED,count=COUNT)
paths=['pilot.py','analysis17.py','detector.py','verify.py','PROTOCOL.md','confirm/PLAN.md',
       '../../src/heatmap.py','../../src/detect_heatmap.py','../../src/ground_truth.py',
       '../../src/metrics.py','../kinematics/measure.py']
with (HERE/'lock.json').open('x',encoding='utf8') as file:
    json.dump(dict(environment=env,files={p:digest((BASE/p).read_bytes()) for p in paths}),file,indent=2)
