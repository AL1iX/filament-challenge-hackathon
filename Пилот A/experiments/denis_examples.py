"""Plot measured changes in the two fusion experiments on validation."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from denis_compare import evaluator, reference, VAL, ROOT, inputs, write_rows

RESULTS = ROOT / "docs/experiments"


def load(experiment):
    points = defaultdict(list)
    with (RESULTS/f"denis-{experiment}-results"/"predictions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            points[r["method"],r["record"],int(r["frame"])].append((float(r["x"]),float(r["y"])))
    return points


def draw(path, raw, mask, truth, old, new, center, caption):
    width, zoom = 44, 6
    size = width * zoom
    origin = np.clip(np.rint(center).astype(int)-width//2,0,np.array(raw.shape[::-1])-width)
    x,y = origin
    crop = np.s_[y:y+width,x:x+width]
    a,b = np.percentile(raw,(10,99.9))
    gray = np.uint8(np.clip((raw[crop].astype(float)-a)/max(b-a,1),0,1)*255)
    canvas = Image.new("RGB",(4*(size+4),size+65),"#151b26")
    pen = ImageDraw.Draw(canvas)
    pen.text((10,7),caption,fill="white")
    for col, label in enumerate(("Raw","Egor A mask","Static","After fusion")):
        offset = col*(size+4)
        image = np.uint8(mask[crop])*255 if col==1 else gray
        canvas.paste(Image.fromarray(image).resize((size,size),Image.Resampling.NEAREST),(offset,26))
        pen.text((offset+8,size+36),label,fill="white")
        if col < 2:
            continue
        for group,r,c in ((truth,9,"#50ff9b"),(old if col==2 else new,15,"#ffab3d")):
            for p in group:
                dx,dy = (np.array(p)-origin+.5)*zoom
                if r <= dx < size-r and r <= dy < size-r:
                    u,v = offset+dx,26+dy
                    pen.ellipse((u-r,v-r,u+r,v+r),outline=c,width=3)
    canvas.save(path)


def main():
    output = RESULTS/"denis-fusion-results"
    truth = reference("validation",VAL)
    metrics = evaluator()
    fusion,rescue = load("fusion"),load("rescue")
    cases = []
    for group,rec,raw,_,_,masks,_ in inputs():
        if group != "validation" or rec not in ("S0021","S0025","S0060"):
            continue
        for t in range(len(raw)):
            old = fusion["static",rec,t]
            if sorted(old) != sorted(rescue["static",rec,t]):
                raise ValueError("Inconsistent inputs")
            target = truth[rec,t]
            for method, source in (("filtered_gap",fusion),("rescue",rescue)):
                new = source[method,rec,t]
                changes = set(old)^set(new)
                if len(changes)!=1:
                    continue
                point = changes.pop()
                before, after = [len(metrics.match(target,p,3)) for p in (old,new)]
                delta = after-before
                file = f"{method}-{rec}-{t:02}.png"
                caption = f"{rec}   frame {t:02}   |   {method}   |   green: reference    orange: prediction"
                draw(output/file,raw[t],masks[t],target,old,new,point,caption)
                cases.append(dict(method=method,record=rec,frame=t,x=point[0],y=point[1],
                                  delta_tp=delta,delta_fp=len(new)-len(old)-delta,file=file))
    write_rows(output/"examples.csv",cases)


if __name__ == "__main__":
    main()
