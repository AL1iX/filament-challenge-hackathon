"""Generate a standalone, offline summary from the exported CSV files."""
import json
from events import HERE, read
data = {}
for r in read(HERE/"temporal_summary.csv"):
    if r["speed"]!="all":
        data.setdefault(r["threshold"],{}).setdefault(r["speed"],{})[r["lag"]] = [
            float(r["f1"]),int(r["lost"]),int(r["events"]),int(r["fp"])]
stats = {r["threshold"]:[float(r[k]) for k in ("interaction","lo","hi")]
         for r in read(HERE/"speed.csv") if r["other"]=="4" and r["measure"]=="F1"}
html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Трек B · Временной шаг</title>
<style>
*{box-sizing:border-box}body{max-width:980px;margin:2rem auto;background:#f6f7f5;color:#142e38;padding:0 20px;font:17px/1.45 system-ui,sans-serif}
article{background:white;border:1px solid #d5dfdf;border-radius:14px;padding:1.3rem;margin:16px 0}
h1,h2,p{margin:0 0 .6em}h1{font-size:clamp(26px,4vw,39px);line-height:1.12}h2{font-size:20px}
small{color:#425762}button{background:white;color:#1b3d4b;border:1px solid #90a6af;border-radius:8px;font:inherit;padding:.25em .8em;cursor:pointer;margin:.2em}
button[aria-pressed=true]{background:#113848;color:white}
.row{display:grid;grid-template-columns:6.5em 1fr 4.7em;gap:.45em;align-items:center;font-size:.95em}
b{font-variant-numeric:tabular-nums}svg{width:100%;height:auto}text{font-family:system-ui,sans-serif;fill:#37525d;font-size:16px}
.track{background:#e8eef0;height:.8em;border-radius:8px;overflow:hidden}.track i{display:block;height:100%;background:#116761}
#message{font-size:1.13em;font-weight:650}summary{cursor:pointer}
@media print{body{margin:0}article{break-inside:avoid}}@media(max-width:540px){article{padding:.75rem}body{font-size:15px;padding:0 10px}}
</style>
<small>FILAMENT CHALLENGE 2026　/　ТРЕК B　/　DEVELOPMENT</small>
<h1>Как далеко можно брать соседние кадры?</h1>
<p>45 синтетических роликов · 990 центральных кадров · 2 387 точек. Меняем только два боковых кадра трёхкадрового детектора repeat OOF.</p>
<article><label>Порог отбора </label><span id="controls"></span>
<p id="message" aria-live="polite"></p>
<svg id="plot" viewBox="0 0 640 290" role="img" aria-label="Микро-F1 в процентах для шага 1, 2 и 4"></svg>
<div><b style="color:#a33617">● Быстрый режим</b>　<b style="color:#116761">■ Медленный режим</b></div>
<p id="contrast"></p><small id="foot"></small></article>
<article><h2>Когда пара нитей полностью исчезает из детекций</h2>
<p>Доля встреч без единого верного совпадения. Меньше — лучше. Масштаб полос от 0 до 100%.</p><div id="lost"></div></article>
<article><h2>Где полезно сравнение формы?</h2>
<p>Ошибки связи между кадрами на 9 валидационных роликах при известных осях. Участники пересечения дают 31 ошибку из 882 при сопоставлении центров и 5 из 882 с учётом формы.</p>
<div id="bars"></div><small>Показаны ошибки на всех 9 358 связях. Три средних варианта уточняют одинаковые 895 строк матриц. Шкала от 0 до 100 ошибок. Этот опыт не зависит от порога на верхнем графике.</small></article>
<details open><summary>Как читать результат</summary>Угол, шум, режим камеры и длительность встреч связаны с составом выборки. Скорость не рандомизирована. Интервалы получены повторной выборкой роликов внутри двух групп. Это поисковый анализ, без пересмотра test. Встреча — непрерывная серия пересечений одной пары ID внутри рассматриваемого окна. См. README.md рядом с этим файлом.</details>
<script>
const data=DATASET,stats=STATS,el=id=>document.getElementById(id);
const fmt=x=>x.toFixed(2).replace('.',',');
const row=(s,w,n,c)=>'<div class="row"><span>'+s+'</span><span class="track"><i style="width:'+w+'%;background:'+c+'"></i></span><b>'+n+'</b></div>';
const red='#a33617',green='#116761';
function draw(th){
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===th)));
const d=data[th],a=d.fast,b=d.slow,[delta,lo,hi]=stats[th];
const loss=v=>fmt(v[1][0]-v[4][0]);
el('message').textContent='Потеря микро-F1 при переходе от ±1 к ±4 кадрам. Быстрый режим '+loss(a)+' п.п., медленный '+loss(b)+' п.п.';
const y=v=>248-v*2.35,x=k=>90+(k-1)*155,txt=(u,v,t)=>'<text x="'+u+'" y="'+v+'" text-anchor="middle">'+t+'</text>';
let svg=txt(80,21,'Микро-F1, %'),bars='';
for(let v=0;v<=80;v+=20)svg+=txt(31,y(v)+5,v)+'<path d="M56 '+y(v)+'H610" stroke="#d4dedf"/>';
for(const k of [1,2,4]) svg+=txt(x(k),278,'±'+k);
for(const [v,c,title,dy] of [[a,red,'Быстрый · 11 записей',23],[b,green,'Медленный · 34 записи',-13]]){
bars+='<b>'+title+'</b>';
svg+='<polyline stroke="'+c+'" stroke-width="3" fill="none" points="'+[1,2,4].map(k=>x(k)+','+y(v[k][0])).join(' ')+'"/>';
for(const k of [1,2,4]){
let [f,n,m]=v[k],xx=x(k),yy=y(f);
svg+=(v===a?'<circle cx="'+xx+'" cy="'+yy+'" r="5" fill="'+c+'"/>':'<rect x="'+(xx-5)+'" y="'+(yy-5)+'" width="10" height="10" fill="'+c+'"/>')+txt(xx,yy+dy,fmt(f));
bars+=row('±'+k+'　'+n+'/'+m,n/m*100,fmt(100*n/m)+'%',c);
}}
el('plot').innerHTML=svg;el('lost').innerHTML=bars;
el('contrast').textContent='Разность потерь '+fmt(delta)+' п.п. Центральные 95% бутстрэпа от '+fmt(lo)+' до '+fmt(hi)+' п.п.';
el('foot').textContent=th==='0.37'?'Порог 0,37 даёт 6 183 ложные точки при шаге 1. Интервал включает ноль. Отрицательная потеря означает рост F1.':th==='0.47'?'Исходный порог этапа 8. Сравнение на одинаковых центральных кадрах, допуск 3 пикселя.':'Дополнительный порог для проверки чувствительности.';
}
for(const th of ['0.37','0.47','0.57']){let b=document.createElement('button');b.value=th;b.textContent=th.replace('.',',');b.onclick=()=>draw(th);el('controls').append(b)}
el('bars').innerHTML=[['Центры',91],['Детектор',67],['Близость',57],['Обмен',53],['Вся форма',49]].map(([s,v])=>row(s,v,v,green)).join('');
draw('0.47');
</script></html>"""
(HERE/"results.html").write_text(html.replace("DATASET",json.dumps(data)).replace("STATS",json.dumps(stats)),encoding="utf-8")

