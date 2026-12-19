"""Plot measured detection locations on microscopy data for the final report."""
from PIL import Image,ImageDraw
import tifffile
from finalize import OUT, PACKAGE, DATA, REAL, B, read_raw, load, np, csv, shutil
from examples import font
from metrics import match

EX = PACKAGE/"examples"
INK = "#152C42"
AQUA = "#24e5c4"
PINK = "#ff557a"
GOLD = "#ffca45"


def panel(name,title,labels,images,centers,points,footer):
    canvas=Image.new("RGB",(1000,492),"#edf2f6")
    pen=ImageDraw.Draw(canvas)
    pen.text((22,15),title,font=font(27,True),fill=INK)
    for i,((x,y),frame,marks,label) in enumerate(zip(centers,images,points,labels)):
        left=22+322*i
        pen.text((left,65),label,font=font(19,True),fill=INK)
        a=frame[y-25:y+26,x-25:x+26]
        low,high=np.percentile(a,[4,99.8])
        pixels=np.uint8(np.clip((a.astype(float)-low)*220/max(1,high-low),0,255))
        tile=Image.fromarray(pixels).convert("RGB").resize((306,306),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(tile)
        for u,v,kind in marks:
            a,b=(u-x)*6+152.5,(v-y)*6+152.5
            if kind=="ref":
                draw.ellipse((a-14,b-14,a+14,b+14),outline=GOLD,width=3)
            else:
                col=PINK if kind=="fp" else AQUA
                for xx,yy in ((9,0),(0,9)):
                    draw.line((a-xx,b-yy,a+xx,b+yy),fill=col,width=3)
        canvas.paste(tile,(left,98))
    pen.text((22,420),footer,font=font(18),fill=INK)
    pen.text((22,451),"Окна 51 × 51 px    /    Контраст каждого окна нормирован для просмотра",font=font(16),fill="#53677b")
    canvas.save(EX/name,optimize=True)


def build():
    truth,pred=load(OUT/"reference/test",OUT/"test.csv")
    k=("S0051",2)
    hit={j for _,j,_ in match(truth[k],pred[k],3)}
    marks=[(x,y,"ref") for x,y in truth[k]]+[(x,y,"tp" if j in hit else "fp") for j,(x,y) in enumerate(pred[k])]
    panel("synthetic.png","Синтетика   /   S0051, кадр 2",["Совпадение","Лишняя точка","Пропуск в паре"],
          [read_raw(DATA,k[0])[2]]*3,[(103,240),(207,131),(286,145)],[marks]*3,
          "Жёлтое кольцо — эталон. Бирюзовый плюс — совпадение, красный — ложное срабатывание.")
    real=tifffile.imread(REAL)
    shutil.copyfile(B/"результаты/motion/real_static.csv",EX/"real.csv")
    with (EX/"real.csv").open() as f:
        rows=list(csv.DictReader(f))
    times=[22,23,24]
    panel("real.png","Реальная съёмка   /   один участок в трёх кадрах",[f"Кадр {i}" for i in times],
          [real[t] for t in times],[(97,260)]*3,
          [[(float(r["x"]),float(r["y"]),"pred") for r in rows if int(r["frame"])==t] for t in times],
          "Бирюзовый плюс — прогноз. Для этой записи нет эталонной разметки пересечений.")
    for name in ("S0051","S0055"):
        group="test" if name=="S0051" else "validation"
        shutil.copyfile(OUT/"predictions"/group/f"{name}.csv",EX/f"{name}.csv")


if __name__=="__main__":
    build()
