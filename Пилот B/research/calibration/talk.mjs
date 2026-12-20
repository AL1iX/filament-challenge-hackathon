import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
const {SKILL_DIR:skill,RUNTIME_PYTHON:py,RUNTIME_NODE_MODULES:modules}=process.env
const imp=file=>import(pathToFileURL(file).href)
const {Presentation,PresentationFile,FileBlob}=await imp(path.join(modules,'@oai/artifact-tool/dist/artifact_tool.mjs'))
const {makeSpeakerNotesParagraphs,finalizePresentation}=await imp(path.join(skill,'container_tools/artifact_tool_utils.mjs'))
const {defineLayoutSlot,fillLayoutSlot}=await imp(path.join(skill,'container_tools/native_layout_slots.mjs'))
const dir=process.cwd(), ver=process.argv[2],tmp=path.join(dir,'build'+ver),out=path.join(dir,'talk')
await fs.mkdir(tmp,{recursive:true});await fs.mkdir(out,{recursive:true})
const fontPolicy={basis:'design',families:['Arial']}
const deck=Presentation.create({slideSize:{width:1280,height:720}})
const navy='#102B42', teal='#00766C', gray='#41566A', white='#FFFFFF'
const pos=(left,top,width,height)=>({left,top,width,height})
const style=(pt,bold=false,color=navy)=>({typeface:'Arial',fontSize:pt+'pt',bold,color,verticalAlignment:'top',alignment:'left',insets:{left:0,top:0,right:0,bottom:0},autoFit:'none',wrap:'square'})
const master=deck.masters.add('Filament')
function layout(name,cover){
 const l=deck.layouts.add(name);l.setParentLayoutId(master.id)
 const slot=(type,index,position,sty)=>defineLayoutSlot(l,{name:type==='title'?'Title':'Subtitle',type,index,position,style:sty})
 return [l,slot('title',0,cover?pos(55,207,550,235):pos(60,40,1170,67),style(cover?42:32,true,cover?white:navy)),slot('subtitle',1,cover?pos(56,112,550,60):pos(62,115,1155,81),style(cover?18:19,false,cover?'#87E0CD':gray))]
}
const cover=layout('Обложка',true),body=layout('Доклад',false)
function page(title,sub,cues,sources,first=false){
 const [l,h,b]=first?cover:body
 const s=deck.slides.add({layoutId:l.id});s.background.fill=first?navy:white
 fillLayoutSlot(s,h,title);fillLayoutSlot(s,b,sub)
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources})
 return s
}
function text(s,name,str,x,y,w,h,pt=19,bold=false,color=navy){
 const sh=s.shapes.add({name,geometry:'textbox',position:pos(x,y,w,h),fill:'none',line:{style:'solid',width:0,fill:'none'}})
 sh.text=str;sh.text.style=style(pt,bold,color)
}
async function img(s,file,x,y,w,h,alt,fit='contain'){
 const b=await fs.readFile(file)
 s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),alt,contentType:'image/png',fit,position:pos(x,y,w,h)})
}
function table(s,values,widths,y,row=67,left=60){
 const t=s.tables.add({rows:values.length,columns:widths.length,left,top:y,width:widths.reduce((a,b)=>a+b),height:row*values.length,columnWidths:widths,values})
 t.borders.assign({style:'solid',fill:white,width:1})
 values.forEach((v,i)=>{t.rows[i].height=row;v.forEach((x,j)=>{
 const c=t.getCell(i,j)
 c.fill=i===0?navy:i%2?'#EAF1F4':'#F5F8F9'
 c.text.style={...style(17,i===0,i===0?white:navy),alignment:j?'right':'left',verticalAlignment:'middle',insets:{top:4,bottom:4,left:12,right:12}}
 })})
}
const report='Комплект eLearn B, report.md, ',study='Пилот B/research/',rules='Правила, задание, условия.txt, '
let s=page('Детекция пересечений\nфиламентов','Filament Challenge 2026, трек B',['Задача состоит в том, чтобы по каждой серии изображений вернуть точки пересечения разных нитей. Покажу результат на одинаковых данных, пример ошибки и опыт, который помог её изучить.'],[rules+'трек B.','Реальная съёмка, кадр 22. Яркость для показа от 1-го до 99,9-го процентиля. https://doi.org/10.5281/zenodo.21991618'],true)
await img(s,'frame.png',640,0,640,720,'Кадр 22 реальной съёмки','cover')
text(s,'Presenter','Егор',57,570,460,55,21,true,white)
s=page('Как Static находит пересечения','Для каждого кадра нужны координаты точек, в которых пересекаются оси разных нитей',['Маска теряет сведения о том, какие нити образуют узел. Мы сравнили скелетизацию с прямым предсказанием точек по яркости.','На границах времени повторяем крайний кадр. Карта основной сети имеет вес 0,75, средняя карта остальных пятнадцати сетей получает 0,25. Фильтр использует 12 признаков. Название Static относится к фильтру.'],[rules+'трек B, строки 127–138.',report+'разделы 1 и 2. RUN.md, формат CSV.'])
for(const [i,t,b] of [[0,'Вход','Алгоритм читает TIFF и берёт текущий кадр вместе с двумя соседними. Маски и траектории для запуска не нужны.'],[1,'Поиск точек','16 сетей строят общую карту отклика. Для каждого пика алгоритм уточняет координаты по яркости отклика в окне 5 × 5.'],[2,'Результат','Логистический фильтр отбирает точки. В CSV для каждой из них записаны имя серии, номер кадра, x, y и оценка уверенности.']]){
 text(s,'stage '+i,t,62,222+i*139,300,65,23,true,teal)
 text(s,'description '+i,b,377,222+i*139,824,122,20)
}
s=page('На валидации микро-F1 выросла с 34,62 до 70,69%','Все методы сравнили на одних и тех же 270 кадрах из девяти записей. Допуск составил 3 пикселя',['Эталонные точки получены по пересечениям полилиний разных идентификаторов. В каждой паре прогноз и эталон используются только один раз.','Суммарно 422 совпадения, 140 лишних и 210 пропусков. Фильтр с отдельными признаками движения дал 69,81%.'],[report+'раздел 3, таблица сравнения вариантов на validation.'])
table(s,[['Метод','Микро-F1'],['Поиск узлов на скелете маски','34,62%'],['Геометрия, яркость и соседние кадры','58,31%'],['Сеть с дообучением на трудных примерах','68,55%'],['Ансамбль до фильтрации','69,17%'],['Static с логистическим фильтром','70,69%']],[850,310],202,62)
text(s,'Conclusion','Прямой поиск точек и отбор пиков дали прирост 36,07 п.п. к скелетизации.',62,598,1150,93,20,true,teal)
s=page('Static нашёл 958 из 1 411 пересечений','Внутренняя проверка на 18 отложенных синтетических записях после фиксации модели',['Из 72 записей 45 использовали для разработки, 9 для выбора решения, 18 оставили для оценки. Кадры одного ролика не делили.','Точность равна 958 / 1156, полнота равна 958 / 1411. Микро-F1 считаем по суммам. При равном весе роликов макро-F1 составляет 70,69%. Состав выборки влияет на результат.','Оценку организатора ещё предстоит подтвердить. Порог 3 пикселя относится к нашей методике.'],[report+'разделы 3.1 и 3.2. Внутренние метрики взяты из готового отчёта.'])
table(s,[['Допуск','Совпадения','Лишние точки','Пропуски','Микро-F1'],['2 пикселя','945','211','466','73,63%'],['3 пикселя','958','198','453','74,64%'],['5 пикселей','965','191','446','75,19%']],[200,236,266,220,238],202,69)
text(s,'Precision','При допуске 3 пикселя точность составила 82,87%, полнота 67,90%.',62,514,1156,65,21,true,teal)
text(s,'Qualification','Расширение допуска до 5 пикселей вернуло всего семь совпадений. Основные потери связаны с пропущенными точками.',62,588,1140,109)
s=page('Два близких пересечения могут дать один пик','В кадре 2 записи S0051 алгоритм нашёл семь точек, добавил одну лишнюю и пропустил одну',['Слева виден верный прогноз. В центре красный плюс обозначает лишнюю точку. Справа два жёлтых кольца соответствуют двум целям, но алгоритм принял один пик.','На валидации попытка разделять близкие пары вернула пять точек ценой 17 ложных ответов. Поэтому её не включили в Static.'],[report+'раздел 3.2, готовая иллюстрация examples/synthetic.png.'])
await img(s,'../../../комплект-eLearn-B/examples/synthetic.png',139,183,1002,493,'Совпадение, ложное срабатывание и пропуск в паре')
s=page('Что видно на реальной съёмке','На 30 кадрах Static отметил семь точек. В кадрах 22–24 отметка остаётся около координат (97, 260)',['Здесь показан один и тот же участок. Прогнозы на кадрах 22 и 24 имеют координаты (97,22 и 259,41) и (97,09 и 259,80).','В чистом окружении ранее повторили 147 прогнозов S0055 и семь на реальной записи. Совпадение результатов проверяет воспроизводимость.'],[report+'раздел 4, examples/real.csv и examples/real.png. RUN.md.'])
await img(s,'../../../комплект-eLearn-B/examples/real.png',60,211,796,392,'Три кадра реального видео')
text(s,'Interpretation','Граница проверки',887,233,355,78,21,true,teal)
text(s,'Explanation','Метка повторяется в одной области. Без эталонных осей нельзя установить, есть ли здесь пересечение, и измерить полноту на реальной съёмке.',887,310,343,333,19)
s=page('Почему важны оба соседних кадра','В отдельном опыте мы оставили центральный кадр неизменным и меняли только сочетания соседей',['На рисунке красная точка отмечает цель. В каждом боковом канале набор изображений совпадает. Сравниваем средний логит слева и справа до выбора пика. Аддитивные вклады сократятся.','При 4 пикселях обучение с движением снизило разность во всех 12 проверках. В одной она уже была отрицательной. Это шесть пар исследовательских сетей на двух генераторах. Общий дрейф может дать сходный эффект.'],[study+'manuscript/trials.csv, разбиения 1 и 2. Схема из revision/scheme.png.'])
await img(s,'../revision/scheme.png',94,184,1092,354,'Четыре сочетания смещений')
text(s,'Effect','После обучения с движением сеть изменила предпочтение между двумя конфигурациями в 11 из 12 проверок при смещении 4 пикселя.',60,563,1165,130,21,true,teal)
s=page('Как часто сеть ошибается без пересечения','Для каждой сети выбрали порог на 240 кадрах без цели. Затем проверили по 300 новых пар на каждом генераторе',['Укоротили одну нить так, чтобы конец не доходил до пересечения. Считаем долю отрицательных кадров хотя бы с одним ответом. В таблице каждая пара чисел показывает обучение без движения и с движением.','Для успеха нужны не более 10% у обеих групп и положительная нижняя граница интервала выигрыша полноты. На растеризации исходные пороги тоже прошли проверку.'],[study+'calibration/PLAN.md, summary.csv и contrasts.csv.'])
table(s,[['Порог выбрали на','Проверили на','Кадры с ошибкой','Полнота'],['Моффате','Моффате','10,52 → 8,00%','7,22 → 36,07%'],['Моффате','Растеризации','0,70 → 0,00%','7,15 → 42,04%'],['Растеризации','Моффате','52,74 → 63,56%','70,11 → 100%'],['Растеризации','Растеризации','10,93 → 10,22%','48,33 → 97,22%']],[290,255,318,297],215,60)
text(s,'Key','Стрелка показывает переход от обучения без движения к обучению с движением.',60,540,1160,74,18)
text(s,'Finding','Обе группы уложились в лимит 10% только во второй строке.',60,620,1160,76,21,true,teal)
s=page('Когда обучение с движением помогает','Сравнение исследовательских сетей при исходных порогах. Веса конкурсной модели Static мы сохранили',['Слева и справа от стрелки те же два режима обучения. Ложные точки суммируются по всем запускам. На исходных записях каждый кадр оценили трижды, по одному разу для каждой инициализации.','На 45 записях при переносе порогов с Моффата и растеризации F1 модели с движением упала до 34,65% и 62,84%. Модель с движением не дала устойчивого выигрыша.'],[study+'calibration/summary.csv и contrasts.csv.'])
table(s,[['Данные','Микро-F1','Лишние точки'],['180 сцен со смешанным движением','58,84 → 65,83%','467 → 528'],['45 записей для разработки','70,68 → 69,94%','1 545 → 1 746']],[570,315,275],217,78)
text(s,'Conclusion','На новых сценах сеть нашла больше целей. На исходных записях дополнительные ложные точки перевесили этот выигрыш.',62,499,1150,159,23,true,teal)
s=page('Что готово для проверки по треку B','Static автоматически выдаёт координаты пересечений по кадрам. На валидации выигрыш к скелетизации составил 36,07 п.п. микро-F1',['Егор определял направления экспериментов, целевую метрику и принимал решение о составе сдачи. Помощь Codex в программировании, расчётах и подготовке материалов раскрыта в отчёте.','Готов показать пример CSV и объяснить пропуск близкой пары. На контроле нужно сверить формат с приложением организатора и использовать зафиксированное решение без подстройки.'],[report+'разделы 3–5. RUN.md. Правила, разделы о контроле и защите.'])
for(const [i,t,b] of [[0,'Повторяемость','В чистом окружении повторили все 154 прогноза на двух примерах. В комплекте есть инструкция запуска и примеры CSV.'],[1,'Ограничение','Две близкие цели могут слиться в один пик. Попытка разделить их на валидации дала 5 дополнительных совпадений и 17 лишних точек.'],[2,'Следующий шаг','Запустить Static на контрольных данных без изменения параметров. Для научной работы отдельно проверить выводы на размеченной реальной съёмке.']]){
 text(s,'item '+i,t,62,230+i*149,305,95,21,true,teal)
 text(s,'detail '+i,b,380,230+i*149,835,142,19)
}
const candidatePath=path.join(tmp,'candidate.pptx'),finalPath=path.join(out,'Track_B_'+ver+'.pptx')
await (await PresentationFile.exportPptx(deck)).save(candidatePath)
await finalizePresentation({workspaceDir:dir,candidatePath,finalPath,pythonExecutable:py,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'), layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'), layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...[3,4,8,9].flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:[3,4,8,9], fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(tmp,'validated.json')})
const saved=await PresentationFile.importPptx(await FileBlob.load(finalPath))
for (const [i,slide] of saved.slides.items.entries()){const png=await saved.export({slide,format:'png',scale:0.65});await fs.writeFile(path.join(tmp,(i+1)+'.png'),new Uint8Array(await png.arrayBuffer()))}
