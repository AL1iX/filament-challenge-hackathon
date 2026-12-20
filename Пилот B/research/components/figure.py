"""Paired F1 comparison and width-specific response to normal displacement."""
import csv,xml.etree.ElementTree as ET
from pathlib import Path
root=Path(__file__).parent
rows=list(csv.DictReader((root/'curves.csv').open()))
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1120',height='580',viewBox='0 0 1120 580')
def add(tag,**kw):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
ink='#193245'
def text(x,y,s,size=15,c=ink,w=400,a='start'):
    add('text',x=x,y=y,text_anchor=a,font_size=size,fill=c,font_weight=w,font_family='Segoe UI, Arial, sans-serif').text=s
def line(x,y,u,v,c='#d9e3e8',w=1):
    add('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w)
add('rect',width=1120,height=580,fill='white')
text(34,39,'Направление движения и детекция пересечений',27,w=700)
text(34,70,'Микро-F1@3, %   ·   Прямые нити   ·   108 отложенных сцен   ·   Положение центра фиксировано',16)
colors=['#067669','#b33e44','#315da3']
def plot(x0,pairs,color):
    points=[(x0+x*56,475-3.1*y) for x,y in sorted(pairs)]
    add('polyline',points=' '.join(f'{x},{y}' for x,y in points),stroke=color,stroke_width=3,fill='none')
    for x,y in points:
        add('circle',cx=x,cy=y,r=4.5,fill=color)
def legend(x,name,c):
    line(x,144,x+22,144,c,3)
    text(x+30,149,name,15,c,600)
for i,x0 in enumerate([77,628]):
    text(x0,112,['Сдвиг по одной оси, ширина ≈ 5 px','Поперечный сдвиг при разной ширине'][i],19,w=600)
    for k in range(0,101,20):
        y=455-3.1*k+20
        line(x0,y,x0+448,y)
        text(x0-10,y+5,str(k),14,ink,400,'end')
    for k in range(9):
        text(x0+56*k,500,str(k),14,ink,400,'middle')
    text(x0+224,529,['Сдвиг вдоль или поперёк, px','Сдвиг поперёк, px'][i],16,w=600,a='middle')
curves=[r for r in rows if r['kind']=='straight']
legend(77,'Вдоль',colors[0])
legend(210,'Поперёк',colors[1])
for k,tag in enumerate(['L','P']):
    plot(77,[(int(r[tag]),float(r['value'])) for r in curves if r['sigma']=='2.0' and r['L']!='all' and r[['P','L'][k]]=='0'],colors[k])
for j,r in enumerate(csv.DictReader((root/'width.csv').open())):
    legend(628+148*j,str(round(float(r['width']),2)).replace('.',',')+' px',colors[j])
    plot(628,[(int(x['P']),float(x['value'])) for x in curves if x['sigma']==r['sigma'] and x['L']=='all'],colors[j])
text(560,564,'Слева вторая составляющая равна нулю. Справа объединены продольные сдвиги 0, 2, 4 и 8 px.',15,a='middle')
ET.ElementTree(svg).write(root/'directions.svg',encoding='utf-8',xml_declaration=True)
ET.parse(root/'directions.svg')
