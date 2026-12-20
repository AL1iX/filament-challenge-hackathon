import csv
from pathlib import Path
import xml.etree.ElementTree as ET
out=Path(__file__).parent
def table(name):
    with (out/(name+'_summary.csv')).open() as h:
        return {(r['model'],r.get('case','all')):r for r in csv.DictReader(h)}
pair=table('pair')
dev=table('dev')
budget=table('budget')
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1120',height='650',viewBox='0 0 1120 650')
def el(tag,**attrs):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
ink='#173348'
teal='#007c74'
red='#b9472d'
grey='#526b7a'
def label(x,y,s,size=16,col=ink,weight=400,anchor='start'):
    el('text',x=x,y=y,font_family='Segoe UI, Arial, sans-serif',font_size=size,font_weight=weight,fill=col,text_anchor=anchor).text=s
def line(x,y,a,b,c='#dce6eb',w=1):
    el('line',x1=x,y1=y,x2=a,y2=b,stroke=c,stroke_width=w)
def num(x):
    return ('%.1f'%float(x)).replace('.',',')
el('rect',width=1120,height=650,fill='white')
label(42,45,'Как движение в обучении меняет детекцию пересечений',28,ink,700)
label(42,76,'240 пар  /  45 записей development  /  фиксированный порог базы в каждом разбиении',17,grey)
for j,(title,cases,names) in enumerate([
    ('Сдвиг в прошлом и будущем, px',['stop','early','both','late','start'],['8 / 0','6 / 2','4 / 4','2 / 6','0 / 8']),
    ('Сдвиг второй нити при первой 4 px',['v0','v1','v2','v3','both'],['0','1','2','3','4'])]):
    x=85+550*j
    label(x-40,126,title,19,ink,600)
    for i in [0,25,50,75,100]:
        y=350-1.9*i
        line(x,y,x+410,y)
        label(x-10,y+5,str(i),14,grey,400,'end')
    for k,name in enumerate(names):
        label(x+102.5*k,374,name,15,grey,400,'middle')
    for tag,col in [('still',red),('motion',teal)]:
        pts=[(x+102.5*k,350-1.9*float(pair[tag,c]['f1'])) for k,c in enumerate(cases)]
        el('polyline',points=' '.join(f'{a},{b}' for a,b in pts),stroke=col,stroke_width=3,fill='none')
        for a,b in pts:
            el('circle',cx=a,cy=b,r=5,fill=col)
label(46,412,'F1, %',16,ink,700)
for x,t,col in [(136,'Неподвижный контроль',red),(420,'8 движущихся примеров из 64',teal)]:
    line(x,407,x+28,407,col,4)
    label(x+40,412,t,16,col,600)
line(42,437,1076,437)
for k,(tag,t) in enumerate([('base','База'),('still','0 из 8'),('mix2','2 из 8'),('mix4','4 из 8'),('motion','8 из 8')]):
    x=515+125*k
    label(x,475,t,17,ink,700,'middle')
    d=dev[tag,'all']
    for i,s in enumerate([num(pair[tag,'both']['f1']),num(d['f1']),str(int(float(d['fp']))),str(int(float(d['empty_fp'])))]):
        label(x,510+i*32,s,17,teal if i==0 else ink,600,'middle')
for i,t in enumerate(['F1 на парах при 4 px, %','F1 на исходных записях, %','Ложные ответы на всех кадрах','Из них на пустых кадрах']):
    label(46,510+i*32,t,17)
label(46,636,'Доли в таблице относятся к восьми синтетическим примерам в пакете из 64. У базы все 64 исходные.',14,grey)
ET.ElementTree(svg).write(out/'results.svg',encoding='utf-8',xml_declaration=True)
ET.parse(out/'results.svg')
