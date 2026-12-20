"""Batch wrapper for the unchanged Static CLI. Record every TIFF including empty outputs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tifffile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    subprocess.run([sys.executable,'-B',str(ROOT/'verify.py')],check=True)
    path=args.input.resolve(strict=True)
    files=[path] if path.is_file() else sorted(p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in ('.tif','.tiff'))
    if not files or len({p.stem.casefold() for p in files})!=len(files):
        parser.error('Expected TIFF files with unique stems')
    if args.out.exists():
        parser.error('Choose a new output directory to avoid overwriting previous results')
    audit={}
    for file in files:
        with tifffile.TiffFile(file) as tf:
            if len(tf.series)!=1 or tf.series[0].axes not in ('YX','TYX','QYX','IYX'):
                parser.error(f'{file.name}: ambiguous axes or multiple series. Check input specification.')
            s=tf.series[0]
            frames,h,w=(1,*s.shape) if len(s.shape)==2 else s.shape
            if s.axes in ('QYX','IYX'):
                print(file.name, s.axes, 'assuming ordered time frames; check acquisition metadata')
            with file.open('rb') as fp:
                digest=hashlib.file_digest(fp,'sha256').hexdigest()
            audit[file.stem]=dict(record=file.stem,axes=s.axes,frames=frames,height=h,width=w,
                                  points=0,sha256=digest)
    args.out.mkdir(parents=True)
    temp=args.out/'pending.csv'
    subprocess.run([sys.executable,'-B',str(ROOT/'src/predict.py'),'--input',str(path),
                    '--output',str(temp),'--device',args.device],check=True)
    with temp.open(encoding='utf-8',newline='') as fp:
        reader=csv.DictReader(fp)
        if reader.fieldnames!=['record','frame','x','y','score']:
            raise ValueError('Unexpected fields')
        for r in reader:
            d=audit[r['record']]
            if not (0<=int(r['frame'])<d['frames'] and 0<=float(r['x'])<d['width'] and
                    0<=float(r['y'])<d['height'] and 0<=float(r['score'])<=1):
                raise ValueError(r)
            d['points']+=1
    with (args.out/'inputs.csv').open('x',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(next(iter(audit.values()))))
        writer.writeheader()
        writer.writerows(audit.values())
    temp.rename(args.out/'predictions.csv')
    print('Completed',len(audit),'inputs,',sum(r['points'] for r in audit.values()),'points')


if __name__=='__main__':
    main()
