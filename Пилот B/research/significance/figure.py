from probe import f,HERE,grid
from xml.etree import ElementTree as ET
rows=f.read(HERE/'curves.csv')
colors=['#2360a4','#008476','#b64622']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="445" viewBox="0 0 1000 445"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#192d43">']
def label(x,y,t,size=15,c='#192d43',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}">{t}</text>')
label(34,35,'Симметричное поперечное движение на новом генераторе',23)
for i,w in enumerate([3,5,7]):
    label(60+135*i,70,f'FWHM {w} px',16,colors[i])
for p,(key,title) in enumerate([('score','Средний максимум в радиусе 3 px'),('f1','Микро-F1, %')]):
    x=62+p*490
    label(x,112,title,19)
    for i in range(6):
        y=350-44*i
        svg.append(f'<path d="M{x} {y}h405" stroke="#d8e1eb"/>')
        label(x-10,y+5,str(i*20 if p else i/5),14,anchor='end')
        label(x+81*i,372,str(2*i),14,anchor='middle')
    for w,c in zip([3,5,7],colors):
        v={r['case']:float(r[key]) for r in rows if r['model']=='base' and int(r['width'])==w}
        pts=[(x+40.5*d,350-220*v[str(d)]/(100 if p else 1)) for d in grid]
        path=' '.join(f'{a:.1f},{b:.1f}' for a,b in pts)
        svg.append(f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="3"/>')
        a,b=max(pts,key=lambda z:z[1])
        svg.append(f'<circle cx="{a}" cy="{b}" r="5" fill="{c}"/>')
label(500,401,'Смещение каждой нити от центра до соседа, px',16,anchor='middle')
label(500,429,'Точки отмечают минимумы на сетке. Три разбиения базы, 180 пересечений и 60 отрицательных сцен.',14,anchor='middle')
svg.append('</g></svg>')
ET.fromstring(''.join(svg))
(HERE/'results.svg').write_text('\n'.join(svg),encoding='utf8')
