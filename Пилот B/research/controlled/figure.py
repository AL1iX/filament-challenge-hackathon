"""Create a self-contained SVG from the two result tables."""
import csv,math
from pathlib import Path
from xml.etree import ElementTree as ET
root=Path(__file__).parent
def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def num(v):
    return f'{v:.2f}'.replace('.',',').replace('-','−')

def main():
    a,b=root,root/'confirm'
    paths=(a,b)
    lines=[]
    effects=[]
    for folder in paths:
        tab=read(folder,'summary')
        y={(int(x['m']),int(x['h'])):float(x['f1']) for x in tab if x['mode']=='shared'}
        assert y[1,2]==y[2,1] and y[1,4]==y[2,2]
        lines.append([y[1,1],y[1,2],y[1,4],y[2,4]])
        for r in read(folder,'effects'):
            if r['metric']=='f1' and r['contrast']=='interaction':
                effects.append([float(r[k]) for k in ('value','lo','hi')])
    blue,teal,ink,muted,grid='#385b9b','#087464','#182c40','#475f75','#dce5eb'
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1100 630',width='1100',height='630')
    def item(tag,**attrs):
        return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    def text(x,y,s,size=16,color=ink,weight=400,anchor='start'):
        item('text',x=x,y=y,font_family='Segoe UI, Arial, sans-serif',font_size=size,font_weight=weight,
             fill=color,text_anchor=anchor).text=s
    def line(x,y,x2,y2,c=grid,w=1):
        item('line',x1=x,y1=y,x2=x2,y2=y2,stroke=c,stroke_width=w)
    item('rect',width=1100,height=630,fill='#ffffff')
    text(35,44,'Как меняется детекция при увеличении пути нити',28,ink,700)
    text(35,77,'Одинаковый центральный кадр во всех условиях одной сцены. Точки показывают микро-F1 по всем сценам.',17,muted)
    text(35,133,'F1 при допуске 3 px, %',20,ink,600)
    text(565,133,'Разница потерь F1, п.п.',20,ink,600)
    text(35,165,'Пилот · 180 сцен',16,blue,600)
    text(225,165,'Новая серия · 207 сцен',16,teal,600)
    v=[z for vals in lines for z in vals]
    lo=math.floor(min(v))-1
    hi=math.ceil(max(v))+1
    def yy(v):
        return 446-240*(v-lo)/(hi-lo)
    for t in range(lo,hi+1,max(1,math.ceil((hi-lo)/6))):
        line(79,yy(t),487,yy(t))
        text(64,yy(t)+5,str(t),15,muted,400,'end')
    for j in range(4):
        text(96+122*j,475,str(2**j),16,muted,400,'middle')
    for i,series in enumerate(lines):
        c=(blue,teal)[i]
        xy=[(96+122*j,yy(t)) for j,t in enumerate(series)]
        item('polyline',points=' '.join(f'{x},{y}' for x,y in xy),fill='none',stroke=c,stroke_width=3,
             stroke_dasharray='7 5' if not i else 'none')
        for j,(x,y) in enumerate(xy):
            item('circle',cx=x,cy=y,r=5,fill=c)
            up=series[j]>lines[1-i][j] or (series[j]==lines[1-i][j] and i==1)
            text(x,y+(-12 if up else 22),num(series[j]),15,c,600,'middle')
    text(283,510,'Множитель скорости × шаг (m × h)',16,ink,600,'middle')
    line(526,121,526,524)
    text(565,165,'Точка — оценка, отрезок — парный 95% интервал',16,muted)
    low=min(0,math.floor(min(v[1] for v in effects)))-1
    high=math.ceil(max(v[2] for v in effects))+1
    def xx(v):
        return 582+456*(v-low)/(high-low)
    line(xx(0),192,xx(0),450,'#8e9ba8',1.8)
    for i,(val,left,right) in enumerate(effects):
        y=233+67*i
        c=(blue,teal)[i//2]
        title=('Пилот' if i<2 else 'Новая серия')+(' · общий шум' if i%2==0 else ' · разный шум')
        text(566,y-18,title,15,c,600)
        text(1053,y-18,f'{num(val)}  [{num(left)} … {num(right)}]',15,ink,400,'end')
        line(xx(left),y,xx(right),y,c,3)
        for t in (left,right):
            line(xx(t),y-6,xx(t),y+6,c,2)
        item('circle',cx=xx(val),cy=y,r=6,fill=c)
    for t in range(low,high+1,max(1,math.ceil((high-low)/7))):
        text(xx(t),475,str(t),15,muted,400,'middle')
    text(812,510,'Потеря при m = 2 минус потеря при m = 1',16,ink,600,'middle')
    line(35,542,1065,542)
    text(35,573,'Потеря — F1 при шаге ±1 минус F1 при шаге ±4. Общий шум означает одну реализацию на канал между условиями.',15,muted)
    text(35,601,'Слева показана серия с общим шумом. Условия с одинаковым m × h дают идентичные входы.',15,muted)
    ET.ElementTree(svg).write(root/'comparison.svg',encoding='utf-8',xml_declaration=True)
    ET.parse(root/'comparison.svg')

if __name__=='__main__':
    main()
