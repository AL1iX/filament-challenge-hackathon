from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import csv
root=Path(__file__).resolve().parent
def read(n):
    with (root/(n+'.csv')).open() as fp:
        return list(csv.DictReader(fp))
a=read('maxima')
stats=read('auc')
im=Image.new('RGB',(1560,690),'white')
d=ImageDraw.Draw(im)
def text(x,y,t,size=32,anchor='mm',c='#142945'):
    d.text((x,y),t,font=ImageFont.truetype('times.ttf',size),anchor=anchor,fill=c)
for j,(src,title) in enumerate([('normal','Профиль Моффата'),('raster','Растеризация')]):
    x=115+755*j
    def point(u,v):
        return (x+620*u,576-465*v)
    text(x+310,28,title,40)
    for t in (0,.25,.5,.75,1):
        for p,q in [(point(t,0),point(t,1)),(point(0,t),point(1,t))]:
            d.line([p,q],fill='#d3dae0',width=2)
        lab=str(t).replace('.',',')
        text(x-14,point(0,t)[1],lab,29,'rm')
        text(point(t,0)[0],605,lab,29)
    d.line([point(0,0),point(1,1)],fill='#9cacbc',width=3)
    for h,(tag,color,lab) in enumerate([('still','#a33f23','Контроль'),('motion','#007c75','Движение')]):
        curves=[]
        for fold in [1,2]:
            for seed in range(17910,17913):
                r=[v for v in a if v['source']==src and int(v['fold'])==fold and int(v['init'])==seed and v['tag']==tag]
                assert len(r)==180
                pos=sorted(float(v['pos']) for v in r)
                neg=sorted([float(v['close']) for v in r],reverse=True)
                curves.append([sum(p>n for p in pos)/180 for n in neg]+[1])
        path=[point(0,0)]
        for i,col in enumerate(zip(*curves)):
            y=sum(col)/6
            path.extend([point(i/180,y),point(min(1,(i+1)/180),y)])
        d.line(path,fill=color,width=5)
        auc=next(float(r['auc']) for r in stats if r['source']==src and r['negative']=='close' and r['tag']==tag)
        text(x+145+h*320,76,lab+'  '+f'{auc:.3f}'.replace('.',','),32,c=color)
text(798,659,'Доля ложных ответов',34)
axis=Image.new('RGB',(500,48),'white')
ImageDraw.Draw(axis).text((250,24),'Доля верных ответов',font=ImageFont.truetype('times.ttf',32),anchor='mm',fill='#142945')
im.paste(axis.rotate(90,expand=True),(0,92))
im.save(root/'roc.png')
