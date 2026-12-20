"""Independent arithmetic checks of the exported tables."""
from pathlib import Path
import csv
from collections import Counter
root=Path(__file__).resolve().parent
def table(file):
    with (root/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
r=table('records.csv')
p=table('pairs.csv')
assert len(r)==45*8*9 and len(p)==702*8
for z in table('results.csv'):
    tag,rule=z['method'],z['rule']
    for mode,key in [('orig','f1'),('tiny','tiny'),('mid','mid')]:
        u=[x for x in r if (x['method'],x['rule'],x['mode'])==(tag,rule,mode)]
        assert len(u)==45
        assert abs(200*sum(int(x['tp']) for x in u)/(2387+sum(int(x['pred']) for x in u))-float(z[key]))<1e-10
        assert sum(int(x['gt']) for x in u)==2387
        assert all(sum(int(x['tp'+str(i)]) for i in range(3))==int(x['tp']) for x in u)
        if mode!='orig':
            v=[x for x in p if x['method']==tag and x['bin']!='2']
            assert sum(int(x[mode+'_'+rule])-int(x['orig_'+rule]) for x in v)==sum(int(x['tp']) for x in u)-int(z['tp'])
            assert all(int(x[mode+'_r49'])<2 for x in v if x['orig_std']=='2')
for x in table('oracle_counts.csv'):
    if x['rule']!='std':
        assert all(int(x[k])==0 for k in ('double_first','double_best','triple_first','triple_best'))
a={(x['rule'],x['lag'],x['metric']):float(x['value']) for x in table('interaction.csv')}
for (rule,lag,metric),v in a.items():
    if metric=='f1':
        assert abs(v-a[rule,lag,'near_contribution']-a[rule,lag,'far_contribution'])<1e-10
print('Verified all record totals, pair controls, capacity bounds and interaction decomposition.')
