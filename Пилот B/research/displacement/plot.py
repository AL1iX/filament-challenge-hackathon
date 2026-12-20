"""Paired curves on a common scale."""
import csv,math
from pathlib import Path
import xml.etree.ElementTree as ET
root=Path(__file__).parent
rows=list(csv.DictReader((root/'curves.csv').open()))
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1200',height='520',viewBox='0 0 1200 520')
def add(tag,**kwargs):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kwargs.items()})
ink='#1b3249'
def label(x,y,s,size=15,c=ink,w=400,a='start'):
    add('text',x=x,y=y,text_anchor=a,font_size=size,fill=c,font_weight=w,font_family='Segoe UI, Arial, sans-serif').text=s
def line(x,y,u,v,c='#d8e1e9',w=1):
    add('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w)
add('rect',width=1200,height=520,fill='white')
label(28,38,'Временной контекст при разной ширине нити',26,w=700)
label(28,70,'Микро-F1@3, %   ·   144 отложенные сцены   ·   Ширина по медиане поперечных профилей',17)
colors=['#997008','#1664ad','#b43950']
for j,c in enumerate(colors):
    x=32+245*j
    line(x,101,x+32,101,c,4)
    label(x+42,106,'FWHM '+str(round(float(rows[j*7]['width']),2)).replace('.',',')+' px',16,c,600)
lo=5*math.floor((min(float(r['value']) for r in rows)-1)/5)
hi=5*math.ceil((max(float(r['value']) for r in rows)+1)/5)
def yy(v):
    return 400-230*(v-lo)/(hi-lo)
for i,title in enumerate(['Скольжение','+ поперечный сдвиг','+ сдвиг и изгиб']):
    x0=57+391*i
    label(x0,147,title,19,w=600)
    for k in range(lo,hi+1,5):
        line(x0,yy(k),x0+322,yy(k))
        label(x0-9,yy(k)+5,str(k),13,ink,400,'end')
    for j,c in enumerate(colors):
        group=rows[i*21+j*7:i*21+j*7+7]
        xy=[(x0+52*k,yy(float(r['value']))) for k,r in enumerate(group)]
        add('polyline',points=' '.join(f'{x},{y}' for x,y in xy),stroke=c,stroke_width=2.6,fill='none')
        for k,(x,y) in enumerate(xy):
            add('circle',cx=x,cy=y,r=4,fill=c)
            if j==0:
                label(x,425,['0','0,625','1,25','2,5','5','10','20'][k],13,ink,400,'middle')
label(600,464,'Заданный путь вдоль траектории до соседнего кадра, px',17,w=600,a='middle')
label(600,495,'Ноль — неподвижные нити с разным шумом кадров. Положительные значения на оси удваиваются.',15,a='middle')
ET.ElementTree(svg).write(root/'grid.svg',encoding='utf-8',xml_declaration=True)
ET.parse(root/'grid.svg')
