"""F1 and architecture response from saved tables."""
from summarize import read,HERE
import xml.etree.ElementTree as ET
rows=read('curves')
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1120',height='602',viewBox='0 0 1120 602')
def add(tag,**kw):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kw.items()})
ink='#172c3c'
def text(x,y,s,size=15,c=ink,w=400,a='start'):
    add('text',x=x,y=y,text_anchor=a,font_size=size,fill=c,font_weight=w,font_family='Segoe UI, Arial, sans-serif').text=s
def line(x,y,u,v,c='#d8e6e9',w=1):
    add('line',x1=x,y1=y,x2=u,y2=v,stroke=c,stroke_width=w)
add('rect',width=1120,height=602,fill='white')
text(34,40,'Как меняется отклик детектора при смещении соседних кадров',26,w=700)
text(34,72,'180 изолированных пересечений   ·   Положение центральных нитей одинаково во всех условиях',16)
colors=['#bc4238','#246bb0','#108467','#8055ab']
def draw(x0,models,case,metric,c):
    data={}
    for r in rows:
        if r['case']==case and r['model'] in models:
            data.setdefault(int(r['p']),[]).append(float(r[metric]))
    assert len(data)==10
    pairs=[(x0+p*37,475-297*sum(v)/len(v)/(100 if metric=='f1' else 1)) for p,v in sorted(data.items())]
    add('polyline',points=' '.join(f'{x},{y}' for x,y in pairs),stroke=c,stroke_width=3,fill='none')
    for x,y in pairs:
        add('circle',cx=x,cy=y,r=4,fill=c)
for i,x0 in enumerate([77,628]):
    text(x0,113,['F1@3, %  ·  repeat','Средний максимум в пределах 3 px'][i],19,w=600)
    for k in range(0,101,20):
        y=475-2.97*k
        line(x0,y,x0+444,y)
        text(x0-10,y+5,str(k) if not i else f'{k/100:.1f}'.replace('.',','),14,ink,400,'end')
    for k in range(0,13,2):
        text(x0+37*k,500,str(k),14,ink,400,'middle')
    text(x0+222,530,'Поперечное смещение, px',16,w=600,a='middle')
def legend(x,name,c):
    line(x,144,x+19,144,c,4)
    text(x+25,149,name,14,c,600)
for j,(key,label) in enumerate([('both','Две нити'),('one','Одна нить')]):
    legend(77+180*j,label,colors[j])
    draw(77,['repeat'],key,'f1',colors[j])
for j,(key,label) in enumerate([('repeat','repeat'),('point','PointNet'),('flat','17 × 17'),('dilated','35 × 35')]):
    legend(628+114*j,label,colors[j])
    draw(628,[key] if not j else [key+'-1751',key+'-1752'],'both','score',colors[j])
text(560,571,'Справа движутся обе нити. Для новых сетей показано среднее двух запусков. Размеры обозначают поля сетей без pooling.',15,a='middle')
ET.ElementTree(svg).write(HERE/'response.svg',encoding='utf-8',xml_declaration=True)
ET.parse(HERE/'response.svg')
