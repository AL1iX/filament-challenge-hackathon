"""Compare four validation crops from the selected heatmap model and stage 3."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch

from detect_heatmap import load_net
from train_heatmap import REF,read_raw
from heatmap import normalize,predict
from metrics import load,match
from ground_truth import DATA
from inspect_b import gray,marker,INK,PAPER,GREEN,PINK,GOLD
from examples import font


def plot(folder,data):
    config=json.loads((folder/"config.json").read_text())
    hard="mode" in config
    baseline="heatmap/pair/validation.csv" if hard else "geometry/validation_temporal.csv"
    truth,old=load(REF/"validation",REF.parent/baseline)
    _,new=load(REF/"validation",folder/"validation.csv")
    nets=[load_net(folder/f"frames-{n}.pt","cuda") for n in config["frames"]]
    with (folder/"points.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if 21<=float(r["x"])<=490 and 21<=float(r["y"])<=490]
    page=Image.new("RGB",(1210,987),PAPER)
    pen=ImageDraw.Draw(page)
    heading="Сложные пересечения   /   до и после дообучения" if hard else "Геометрия и нейросеть   /   проверка на одних и тех же кадрах"
    pen.text((25,19),heading,font=font(30,True),fill=INK)
    pen.text((25,68),"Окно 41 × 41 px     /     Допуск 3 px     /     Чем светлее тепловая карта, тем выше отклик сети",
             font=font(19),fill=INK)
    for i,(tag,title) in enumerate([("both","Нашли оба метода"),("gained","Нашла только сеть"),
                                    ("lost","Пропуск сети"),("neither","Пропустили оба")]):
        if hard:
            title=["Этап 5 разделил пару","Нашёл этап 5","Потеря этапа 5","Оба пропустили"][i]
            candidates=[r for r in rows if r["change"]==tag and r["close"]=="0"]
            if i==0:
                candidates=[]
                for r in rows:
                    if r["close"]!="1" or r["change"]!="gained":
                        continue
                    key=r["record"],int(r["frame"])
                    if len(match(truth[key],new[key],3))==len(truth[key]) and len(match(truth[key],old[key],3))<len(truth[key]):
                        candidates.append(r)
            sample=min(candidates,key=lambda r:float(r["angle"]))
        else:
            sample=next(r for r in rows if r["change"]==tag and r["close"]=="0")
        name=sample["record"]
        t=int(sample["frame"])
        cx,cy=round(float(sample["x"])),round(float(sample["y"]))
        key=name,t
        roi=np.s_[cy-20:cy+21,cx-20:cx+21]
        raw=read_raw(data,name)
        base=Image.fromarray(gray(raw[t])[roi]).resize((246,246),Image.Resampling.NEAREST)
        x=torch.as_tensor(normalize(raw),device="cuda")
        h=torch.stack([predict(net,x,config["views"])[t] for net in nets]).mean(0).cpu().numpy()[roi]
        rgb=np.stack([np.interp(h,[0,.25,.6,1],p) for p in ([13,75,225,255],[20,42,73,246],[49,128,63,149])],axis=-1)
        tile=Image.fromarray(rgb.astype("uint8")).resize((246,246),Image.Resampling.BILINEAR)
        left=130+268*i
        page.paste(tile,(left,139+256))
        pen.text((left,105),title,font=font(20,True),fill=INK)
        for k,detector in [(0,old),(2,new)]:
            img=base.convert("RGB")
            draw=ImageDraw.Draw(img)
            tp={j for _,j,_ in match(truth[key],detector[key],3)}
            for u,v in truth[key]:
                marker(draw,123+(u-cx)*6,123+(v-cy)*6,GOLD,"ring",17)
            for j,(u,v) in enumerate(detector[key]):
                marker(draw,123+(u-cx)*6,123+(v-cy)*6,GREEN if j in tp else PINK,"cross",8)
            page.paste(img,(left,139+k*256))
        pen.text((left,910),f"{name}   /   кадр {t}",font=font(18),fill=INK)
    for k,title in enumerate(["Этап 4","Отклик","Этап 5"] if hard else ["Этап 3","Отклик","Этап 4"]):
        pen.text((20,244+k*256),title,font=font(21,True),fill=INK)
    pen.text((130,949),"Жёлтое кольцо — эталон     /     Зелёный крест — верный прогноз     /     Красный крест — лишний прогноз",
             font=font(17),fill=INK)
    page.save(folder/"examples.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    torch.set_num_threads(4)
    plot(args.output,args.data)
