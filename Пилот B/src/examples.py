"""Plot annotated centerlines in three windows. Axes in image coordinates, y downward."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ground_truth import DATA, SCALE, read_record


def font(size, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf","DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    raise OSError("Install Arial or DejaVu Sans")


def plot(reference, data):
    ink = "#162945"
    colors = ("#007e87","#6047bb")
    page = Image.new("RGB",(1380,670),"#f3f6fa")
    draw = ImageDraw.Draw(page)
    draw.text((40,24),"Пересечения центральных линий",font=font(36,True),fill=ink)
    draw.text((40,79),"Геометрия из tracks.csv    /    Сетка в пикселях    /    Ось Y направлена вниз",
              font=font(21),fill=ink)
    windows = [
        ("development","S0072",11,(5,54),361,351,20,"Обычное пересечение",1),
        ("development","S0072",4,(12,58),95,369,20,"Близкие концы",0),
        ("validation","S0065",7,(13,59),172.5,218.5,3,"Повторные пересечения",4),
    ]
    for j,(group,name,t,ids,cx,cy,span,label,count) in enumerate(windows):
        left = 40+440*j
        size = 410
        tile = Image.new("RGB",(size,size),"white")
        g = ImageDraw.Draw(tile)
        def xy(x,y):
            return (size*(0.5+(x-cx)/span),size*(0.5+(y-cy)/span))
        step = 5 if span==20 else 1
        for offset in range(0,span+1,step):
            v = offset*size/span
            g.line((v,0,v,size),fill="#dbe4ed")
            g.line((0,v,size,v),fill="#dbe4ed")
        curves = read_record(data/(name+".zip"))[0][t]
        for k,track in enumerate(ids):
            line = [xy(x/SCALE,y/SCALE) for x,y in curves[track]]
            g.line(line,fill=colors[k],width=4,joint="curve")
            for x,y in (line[0],line[-1]):
                g.ellipse((x-5,y-5,x+5,y+5), fill=colors[k])
        found = 0
        with (reference/group/"points.csv").open() as f:
            for p in csv.DictReader(f):
                if p["record"]==name and int(p["frame"])==t and f"{ids[0]}:{ids[1]}" in p["pairs"].split("|"):
                    x,y = xy(float(p["x"]),float(p["y"]))
                    if 0 <= x < size and 0 <= y < size:
                        g.ellipse((x-8,y-8,x+8,y+8), fill="#e54324",outline="white",width=2)
                        found += 1
        assert found==count
        page.paste(tile,(left,164))
        draw.text((left,122),label,font=font(24,True),fill=ink)
        draw.text((left,587),f"{name}   /   кадр {t}   /   нити {ids[0]} и {ids[1]}",font=font(20),fill=ink)
        draw.text((left,620),f"Шаг сетки {step} px     •     Точек {found}",font=font(19,True),fill=ink)
    page.save(reference/"examples.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--reference",type=Path,required=True)
    plot(**vars(p.parse_args()))
