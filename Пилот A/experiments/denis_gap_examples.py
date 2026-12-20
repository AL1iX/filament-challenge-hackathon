"""Audit all pixels added by axis100 and compare them visually to brightness alone."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

from denis_bright_gap import bridge_masks, NEIGHBORS, inputs, write_rows


def plot(path,name,t,raw,ref,base,first,final,center):
    size,zoom=34,7
    side=size*zoom
    y,x=np.clip(center-size//2,0,np.array(raw.shape)-size)
    box=np.s_[y:y+size,x:x+size]
    a,b=np.percentile(raw,(10,99.9))
    gray=np.uint8(np.clip((raw[box].astype(float)-a)/max(b-a,1),0,1)*255)
    canvas=Image.new("RGB",(5*(side+3),side+62),"#111924")
    pen=ImageDraw.Draw(canvas)
    pen.text((9,7),f"{name}   frame {t:02}   |   green: correct additions   orange: background",fill="white")
    for j,(label,mask) in enumerate((("Raw",None),("Reference",ref),("Egor",base),
                                      ("Brightness",first),("Brightness + axis",final))):
        tile=np.repeat(gray[...,None],3,axis=-1)
        if mask is not None:
            tile[mask[box]]=(125,189,255)
        if j>=3:
            add=(mask & ~base)[box]
            tile[add & ref[box]]=(35,251,133)
            tile[add & ~ref[box]]=(255,127,23)
        left=(side+3)*j
        canvas.paste(Image.fromarray(tile).resize((side,side),Image.Resampling.NEAREST),(left,25))
        pen.text((left+7,side+35),label,fill="white")
    canvas.save(path)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for group,rec,raw,truth,_,egor,committee in inputs():
        if group!="validation":
            continue
        for t,(frame,ref,base,other) in enumerate(zip(raw,truth,egor,committee)):
            masks=bridge_masks(frame,base,other)
            first, final=masks["bright100"],masks["axis100"]
            if np.any(base & ~final) or np.any(final & ~first):
                raise ValueError("Unexpected mask change")
            regions,n=ndi.label(first & ~base,structure=NEIGHBORS)
            for i in range(1,n+1):
                region=regions==i
                y,x=np.rint(np.argwhere(region).mean(axis=0)).astype(int)
                name=f"{rec}-{t:02}-{i}.png"
                plot(output/name,rec,t,frame,ref,base,first,final,np.array([y,x]))
                rows.append(dict(record=rec,frame=t,x=x,y=y,brightness_pixels=int(region.sum()),
                                 kept_true=int((region & final & ref).sum()),
                                 kept_false=int((region & final & ~ref).sum()),file=name))
    write_rows(output/"changes.csv",rows)
    print(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
