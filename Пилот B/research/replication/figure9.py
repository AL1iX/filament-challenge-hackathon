from train9 import ROOT,f,np,arches,tags
from xml.etree import ElementTree as ET
import math

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="740" viewBox="0 0 1110 740"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif">']
def label(x,y,t,size=15,c='#152e48',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}">{t}</text>')
def line(x,y,a,b,c='#d8e1eb',w=1):
    svg.append(f'<path d="M{x} {y}L{a} {b}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white"/>')
def nice(v):
    return f'{v:.2f}'.replace('.',',').replace('-','−')
colors=['#2a5c9e','#985817','#008070']
rows=f.read(ROOT/'by_seed.csv')
grid=f.read(ROOT/'range.csv')
label(28,37,'Как обучение меняет взаимодействие соседних кадров',25)
label(28,64,'Логит в точке пересечения  ·  240 пар на генератор  ·  одинаковые обучающие записи',16)
for j,(tag,name) in enumerate(zip(tags,['base — исходное обучение','still — неподвижный контроль','motion — обучение с движением'])):
    dot(36+350*j,97,colors[j],7)
    label(51+350*j,102,name,16)
for i,(key,title) in enumerate([('D','Направление, D'),('M','Величина, M')]):
    left=210+440*i
    label(left+144,142,title,19,anchor='middle')
    lim=max(.25,math.ceil(max(abs(float(r[key])) for r in rows)*4)/4)
    for t in [-1,0,1]:
        x=left+144*(1+t)
        line(x,167,x,438,'#7c8fa3' if not t else '#d8e1eb')
        label(x,162,'0' if not t else nice(t*lim),13,anchor='middle')
    for j,(arch,source) in enumerate([(a,s) for a in arches for s in ['moffat','raster']]):
        y=182+69*j
        if not i:
            label(28,y+9,'PointNet' if arch=='point' else 'Late',17)
            label(28,y+28,'Моффат' if source=='moffat' else 'Растеризация',14,'#536275')
        for k,tag in enumerate(tags):
            a=[float(r[key]) for r in rows if (r['source'],r['arch'],r['tag'])==(source,arch,tag)]
            assert len(a)==3
            xx=[left+144*(1+v/lim) for v in a]
            yy=y+17*k
            line(min(xx),yy,max(xx),yy,colors[k],2)
            for x in xx:
                dot(x,yy,colors[k],4.6)
            label(left+314,yy+5,nice(np.mean(a)),14,colors[k])
label(28,465,'Точки показывают три инициализации, числа справа — их средние. Ноль соответствует отсутствию среднего контраста.',15)
label(28,501,'Проверка диапазона D на профиле Моффата',19)
sub=[r for r in grid if r['source']=='moffat']
lim=math.ceil(max(abs(float(r['D'])) for r in sub)*2)/2
for i,arch in enumerate(arches):
    x=85+530*i
    label(x+185,525,'Late' if i else 'PointNet',17,anchor='middle')
    for t in [-1,0,1]:
        y=598-60*t
        label(x-7,y+5,'0' if not t else nice(t*lim),13,anchor='end')
        line(x,y,x+390,y,'#7c8fa3' if not t else '#d8e1eb')
    for k,tag in enumerate(tags):
        last=None
        for d in [1,2,3,4,5,6,8,10]:
            a=[float(r['D']) for r in sub if r['arch']==arch and r['tag']==tag and int(r['distance'])==d]
            assert len(a)==3
            pt=(x+390*(d-1)/9,598-60*np.mean(a)/lim)
            if last:
                line(*last,*pt,colors[k],2)
            dot(*pt,colors[k],4)
            last=pt
            if not k:
                label(pt[0],680,str(d),13,anchor='middle')
label(545,716,'Поперечное смещение каждой нити, px  ·  средние по трём инициализациям  ·  разведочный анализ',15,anchor='middle')
svg.append('</g></svg>')
ET.fromstring(''.join(svg))
(ROOT/'results.svg').write_text('\n'.join(svg),encoding='utf8')
