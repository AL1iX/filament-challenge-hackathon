from pathlib import Path
import csv
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
navy='#16324b'
teal='#007c75'
red='#a33f23'
grey='#516272'
def canvas(w,h):
    global im,d
    im=Image.new('RGB',(w,h),'white')
    d=ImageDraw.Draw(im)
def text(x,y,t,size=34,color=navy,anchor='lm',bold=False):
    font=ImageFont.truetype('timesbd.ttf' if bold else 'times.ttf',size)
    d.text((x,y),t,font=font,fill=color,anchor=anchor)
def line(a,b,color=grey,w=3):
    d.line([a,b],fill=color,width=w)
def save(name):
    im.save(root/name,dpi=(240,240))

def scheme():
    canvas(1560,506)
    for group in range(2):
        x0=group*784
        text(x0+382,33,['По одну сторону','По разные стороны'][group],40,navy,'mm',True)
        for k,t in enumerate(['Прошлое','Центр','Будущее']):
            text(x0+124+244*k,90,t,34,grey,'mm')
        for r in range(2):
            for k,sign in enumerate([1,0,1-2*group]):
                x=x0+124+244*k
                y=204+r*193
                dx=(2*r-1)*sign*43
                d.rounded_rectangle((x-112,y-84,x+112,y+84),7,fill='#eff3f6')
                line((x,y-80),(x,y+80),'#b6c1cb',2)
                for s in [-1,1]:
                    line((x+dx-63,y-63*s),(x+dx+63,y+63*s),navy if k==1 else teal,10)
                d.ellipse((x-6,y-6,x+6,y+6),fill=red)
    save('scheme.png')

def results():
    with (root/'trials.csv').open() as fp:
        data=list(csv.DictReader(fp))
    canvas(1560,747)
    for k,t in enumerate(['Неподвижные добавки','Добавки с движением']):
        x=324+575*k
        d.ellipse((x-10,23,x+10,43),fill=[red,teal][k])
        text(x+24,33,t,36)
    modes=['normal','raster']
    vals=[float(r[tag]) for r in data if r['mode'] in modes for tag in ['motion','still']]
    lim=max(2,int(max(map(abs,vals)))+1)
    for j,key in enumerate(modes):
        x0=185+j*707
        text(x0+318,99,['Профиль Моффата','Растеризация'][j],39,navy,'mm',True)
        def xp(a):
            return x0+318+300*a/lim
        for t in range(-lim,lim+1):
            x=xp(t)
            line((x,143),(x,630),navy if not t else '#d3dce2',3 if not t else 2)
            text(x,667,str(t).replace('-','−'),32,grey,'mm')
        for i,r in enumerate(r for r in data if r['mode']==key):
            y=169+i*54
            if j==0:
                text(20,y,r['fold']+' / '+r['init'][-2:],33)
            if i in (3,6):
                line((x0,y-27),(x0+640,y-27),'#a6b4c0',2)
            a,b=[xp(float(r[t])) for t in ('still','motion')]
            line((a,y),(b,y),grey,4)
            for x,c in [(a,red),(b,teal)]:
                d.ellipse((x-12,y-12,x+12,y+12),fill=c)
    text(18,96,'Серия',32,grey)
    text(865,722,'Контраст направления D, единицы логита',35,navy,'mm')
    save('pairs.png')
if __name__=='__main__':
    scheme()
    if (root/'trials.csv').exists():
        results()
