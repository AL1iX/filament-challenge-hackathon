"""Plot local validation windows and an unlabelled real sequence with detector outputs."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from diagnose_b import grouped
from examples import font
from segment import DATA, REAL, raw_stack
from skeleton import thin

INK="#142945"
PAPER="#f2f5fa"
BLUE="#58def7"
GREEN="#65f397"
PINK="#ff6273"
GOLD="#ffca4e"


def gray(frame):
    lo,hi=np.percentile(frame,[20,99.95])
    return np.uint8(np.clip((frame.astype(float)-lo)*240/max(1,hi-lo),0,255))


def marker(draw,x,y,color,shape,r):
    if shape=="ring":
        draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=3)
    else:
        draw.line((x-r,y-r,x+r,y+r),fill=color,width=3)
        draw.line((x-r,y+r,x+r,y-r),fill=color,width=3)


def sheet(cache,out,real):
    mode=json.loads((out/"branches.json").read_text())["mode"]
    group="real" if real else "validation"
    rows=grouped(out/("real_branches.csv" if real else "errors.csv"))
    windows=([("real",3,249,478,"Две развилки"),
              ("real",12,372,452,"Повторный сигнал"),
              ("real",28,152,120,"Две точки рядом")] if real else
             [("S0065",10,135,402,"Точное совпадение"),
              ("S0005",24,221,376,"Ложная развилка"),
              ("S0025",0,40,355,"Острый угол"),
              ("S0009",6,302,338,"Смещение > 3 px")])
    page=Image.new("RGB",(48+len(windows)*274,714),PAPER)
    pen=ImageDraw.Draw(page)
    pen.text((25,16),"Реальный TIFF   /   кандидаты" if real else "Валидация   /   допуск 3 px",
             font=font(30,True),fill=INK)
    pen.text((26,65),"Вверху исходный сигнал, внизу маска и голубой скелет. Окно 41 × 41 px.",
             font=font(19),fill=INK)
    for i,(name,t,cx,cy,caption) in enumerate(windows):
        left=26+i*274
        raw=raw_stack(REAL if real else DATA/(name+".zip"))[t]
        mask=tifffile.imread(cache/group/mode/(name+".tif"))[t]
        roi=np.s_[cy-20:cy+21,cx-20:cx+21]
        skel=thin(mask)
        rgb=np.full((*mask.shape,3),(16,27,42),dtype=np.uint8)
        rgb[mask>0]=(71,91,117)
        rgb[skel]=(88,222,247)
        raw_plot=Image.fromarray(gray(raw)[roi]).resize((246,246),Image.Resampling.NEAREST)
        plot=Image.fromarray(rgb[roi]).resize((246,246),Image.Resampling.NEAREST)
        g=ImageDraw.Draw(plot)
        for p in rows[name,t]:
            def pos(x,y):
                return ((float(x)-cx)*6+123,(float(y)-cy)*6+123)
            if real:
                marker(g,*pos(p["x"],p["y"]),GOLD,"ring",14)
            elif p["state"]=="TP":
                marker(g,*pos(p["pred_x"],p["pred_y"]),GREEN,"ring",15)
            elif p["state"]=="FP":
                marker(g,*pos(p["pred_x"],p["pred_y"]),PINK,"cross",9)
            else:
                marker(g,*pos(p["x"],p["y"]),GOLD,"ring",10)
        pen.text((left,104),caption,font=font(20,True),fill=INK)
        page.paste(raw_plot,(left,139))
        page.paste(plot,(left,391))
        pen.text((left,644),f"{name}   /   кадр {t}",font=font(18),fill=INK)
    pen.text((26,680),"Жёлтые кольца — прогнозы. Эталон на реальной записи отсутствует." if real
             else "Зелёный круг — совпадение     /     Красный крест — лишняя точка     /     Жёлтый круг — пропуск",
             font=font(18),fill=INK)
    page.save(out/("real_windows.png" if real else "error_windows.png"))


def movie(cache,out,ffmpeg):
    mode=json.loads((out/"branches.json").read_text())["mode"]
    frames=raw_stack(REAL)
    masks=tifffile.imread(cache/"real"/mode/"real.tif")
    rows=grouped(out/"real_branches.csv")
    dest=out/"real_comparison.mp4"
    cmd=[str(ffmpeg),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1088x640",
         "-r","3","-i","-","-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for t,(frame,mask) in enumerate(zip(frames,masks)):
            page=Image.new("RGB",(1088,640),INK)
            pen=ImageDraw.Draw(page)
            pen.text((20,16),"Исходный TIFF",font=font(24,True),fill="white")
            pen.text((556,16),"Скелет и кандидаты",font=font(24,True),fill="white")
            page.paste(Image.fromarray(gray(frame)),(20,60))
            rgb=np.full((*mask.shape,3),(8,15,28),dtype=np.uint8)
            rgb[mask>0]=(55,81,119)
            rgb[thin(mask)]=(88,222,247)
            page.paste(Image.fromarray(rgb),(556,60))
            for p in rows["real",t]:
                marker(pen,556+float(p["x"]),60+float(p["y"]),GOLD,"ring",10)
            pen.text((20,590),f"Кадр {t:02d} / 29",font=font(21),fill="white")
            pen.text((556,590),f"Кандидатов {len(rows['real',t])}   ·   без эталона",font=font(21),fill=GOLD)
            encoder.stdin.write(page.tobytes())
    if encoder.returncode:
        raise RuntimeError("Encoding failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--ffmpeg",type=Path)
    args=p.parse_args()
    for real in (False,True):
        sheet(args.cache,args.output,real)
    if args.ffmpeg:
        movie(args.cache,args.output,args.ffmpeg)
