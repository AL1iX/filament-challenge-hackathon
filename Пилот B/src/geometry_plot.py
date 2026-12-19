"""Plot paired before/after windows with the same reference points."""
import argparse
from pathlib import Path

from PIL import Image,ImageDraw

from geometry import read_raw
from geometry_fit import REF,load,match
from ground_truth import DATA
from inspect_b import gray,marker,INK,PAPER,GREEN,PINK,GOLD
from examples import font


def plot(folder,data):
    truth,old=load(REF/"validation",folder.parent/"baseline/validation_branches.csv")
    _,new=load(REF/"validation",folder/"validation_temporal.csv")
    windows=[("S0005",16,178,413,"Нашли пересечение"),
             ("S0005",24,221,376,"Убрали ложную точку"),
             ("S0025",15,134,159,"Потеряли совпадение"),
             ("S0025",0,40,355,"Острый угол")]
    page=Image.new("RGB",(1180,695),PAPER)
    pen=ImageDraw.Draw(page)
    pen.text((25,16),"Пересечения на одних и тех же кадрах",font=font(31,True),fill=INK)
    pen.text((25,65),"Допуск 3 px    /    Окна 41 × 41 px    /    Примеры из валидационной выборки",
             font=font(19),fill=INK)
    for i,(name,t,cx,cy,caption) in enumerate(windows):
        key=name,t
        raw=gray(read_raw(data,name)[t])
        base=Image.fromarray(raw[cy-20:cy+21,cx-20:cx+21]).resize((246,246),Image.Resampling.NEAREST)
        left=113+264*i
        pen.text((left,105),caption,font=font(19,True),fill=INK)
        for k,detector in enumerate((old,new)):
            img=base.convert("RGB")
            draw=ImageDraw.Draw(img)
            pairs=match(truth[key],detector[key],3)
            tp={j for _,j,_ in pairs}
            for x,y in truth[key]:
                marker(draw,123+(x-cx)*6,123+(y-cy)*6,GOLD,"ring",16)
            for j,(x,y) in enumerate(detector[key]):
                marker(draw,123+(x-cx)*6,123+(y-cy)*6,GREEN if j in tp else PINK,"cross",8)
            page.paste(img,(left,139+k*256))
        pen.text((left,647),f"{name}   /   кадр {t}",font=font(18),fill=INK)
    for k in range(2):
        pen.text((16,244+k*256),f"Этап {2+k}",font=font(21,True),fill=INK)
    pen.text((113,672),"Жёлтое кольцо — эталон     /     Зелёный крест — верный прогноз     /     Красный крест — лишний прогноз",
             font=font(16),fill=INK)
    page.save(folder/"examples.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    plot(args.output,args.data)
