"""Exploratory analysis added after inspection. Standardize empty-frame fraction only."""
from detector import BASE,read,np
import csv
root=BASE/'confirm'
rows=read(root/'scores.csv')
zero=np.array([int(r['gt'])==0 for r in read(root/'scenes.csv')])
target=float(read(root/'domain.csv')[1]['development'])/100
w=np.ones((30001,207))
rng=np.random.default_rng(1702)
for i in range(9):
    w[1:,i::9]=rng.multinomial(23,np.full(23,1/23),size=30000)
a=w@zero
assert min(a)>0
weights=w*np.where(zero[None,:],target/a[:,None],(1-target)/(207-a[:,None]))
assert np.allclose(weights@zero,target)
def f(m,h,x):
    r=[r for r in rows if r['mode']=='shared' and int(r['m'])==m and int(r['h'])==h]
    assert [int(t['scene']) for t in r]==list(range(207))
    tp,p,g=(x@np.array([int(t[key]) for t in r]) for key in ['tp','pred','gt'])
    return 200*tp/(p+g)
def effect(x):
    return f(2,1,x)-f(2,4,x)-f(1,1,x)+f(1,4,x)
primary=effect(w)
assert abs(primary[0]-float(read(root/'effects.csv')[0]['value']))<1e-10
adjusted=effect(weights)
with (root/'empty_check.csv').open('w',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['analysis','value','lo','hi'])
    for name,val in [('primary',primary),('reweighted',adjusted),('change',adjusted-primary)]:
        row=[name,val[0],*np.percentile(val[1:],[2.5,97.5])]
        print(row)
        writer.writerow(row)
