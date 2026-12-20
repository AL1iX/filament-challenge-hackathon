from pathlib import Path
import xml.etree.ElementTree as ET
import csv
root=Path(__file__).parent
grid=list(csv.DictReader((root/'grid_total.csv').open()))
dev=list(csv.DictReader((root/'development.csv').open()))[:6]
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1190',height='635',viewBox='0 0 1190 635')
def add(tag,**kw):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
ink='#172c3c'
def text(x,y,s,size=15,c=ink,w=400,a='start'):
    add('text',x=x,y=y,text_anchor=a,font_size=size,fill=c,font_weight=w,font_family='Segoe UI, Arial, sans-serif').text=s
def line(x,y,u,v,c='#d8e6e9',w=1):
    add('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w)
add('rect',width=1190,height=635,fill='white')
text(34,40,'Что даёт обучение на движущихся пересечениях',27,w=700)
text(34,72,'Слева — отдельные пары нитей. Справа — прогнозы на отложенных записях Filament Challenge.',17)
colors={'base':'#273b50','still':'#b96c13','motion':'#078062','late':'#7449a4','center':'#8297ac','gate':'#ba3d4b'}
labels={'base':'База','still':'Без движения','motion':'С движением','late':'Позднее объединение','center':'Повтор центра','gate':'Локальная замена'}
text(61,117,'F1@3, %',19,w=600)
text(660,117,'Изменение F1 относительно базы, п.п.',19,w=600)
for k in range(0,101,20):
    y=490-2.95*k
    line(61,y,553,y)
    text(50,y+5,str(k),14,ink,400,'end')
for k in range(0,13,2):
    text(61+41*k,515,str(k),14,ink,400,'middle')
for j,tag in enumerate(['base','still','motion','late','gate']):
    c=colors[tag]
    x,y=[(61,144),(156,144),(325,144),(61,171),(317,171)][j]
    line(x,y,x+18,y,c,4)
    text(x+24,y+5,labels[tag],14,c,600)
    sub=[r for r in grid if r['model']==tag and r['case']=='both']
    points=[(61+41*int(r['p']),490-2.95*float(r['f1'])) for r in sub]
    add('polyline',points=' '.join(f'{x},{y}' for x,y in points),stroke=c,fill='none',stroke_width=2.5)
    for x,y in points:
        add('circle',cx=x,cy=y,r=3.5,fill=c)
text(307,550,'Симметричный сдвиг обеих нитей, px',16,w=600,a='middle')
low=min(0,min(float(r['lo']) for r in dev))-.3
high=max(0,max(float(r['hi']) for r in dev))+.3
def xx(v):
    return 663+460*(v-low)/(high-low)
line(xx(0),143,xx(0),515,'#8596a7',2)
for j,r in enumerate(dev[1:]):
    tag=r['model']
    y=193+j*76
    c=colors[tag]
    u,v,z=map(float,[r['lo'],r['hi'],r['delta']])
    text(663,y-20,labels[tag],16,c,600)
    text(1123,y-20,f'{z:+.2f}  [{u:.2f} … {v:.2f}]'.replace('.',','),15,ink,500,'end')
    line(xx(u),y,xx(v),y,c,3)
    for a in [u,v]:
        line(xx(a),y-6,xx(a),y+6,c,2)
    add('circle',cx=xx(z),cy=y,r=6,fill=c)
text(xx(0),539,'0',15,ink,400,'middle')
line(34,570,1150,570)
text(34,600,'180 новых сцен и 45 записей development. На правом графике показаны парные 95%-е интервалы без поправки.',15)
ET.ElementTree(svg).write(root/'results.svg',encoding='utf-8',xml_declaration=True)
ET.parse(root/'results.svg')
