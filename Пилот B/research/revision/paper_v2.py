"""Build the Russian manuscript from article_v2.md and three figures."""
from pathlib import Path
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT,CONTENT_TYPE as CT
from docx.opc.part import XmlPart
from docx.opc.packuri import PackURI
import re
root=Path(__file__).resolve().parent
doc=Document()
doc.core_properties.author=''
doc.core_properties.title='Влияние движения при обучении на детекцию пересечений филаментов'
sec=doc.sections[0]
sec.page_width=Inches(8.5)
sec.page_height=Inches(11)
sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
def el(name,**attr):
    x=OxmlElement('w:'+name)
    for k,v in attr.items():
        x.set(qn('w:'+k),str(v))
    return x
for name,size in [('Normal',12),('Title',18),('Heading 1',15),('Heading 2',13),('Caption',10.5),('Footer',10)]:
    st=doc.styles[name]
    st.font.name='Times New Roman'
    st.font.size=Pt(size)
    st.font.color.rgb=RGBColor(0,0,0)
    st.font.bold=name.startswith('Heading') or name=='Title'
    st.font.italic=False
    fonts=st.element.get_or_add_rPr().rFonts
    for k in list(fonts.attrib):
        if 'theme' in k.lower():
            del fonts.attrib[k]
    pf=st.paragraph_format
    pf.space_before=Pt(10 if name.startswith('Heading') else 0)
    pf.space_after=Pt(6)
    pf.line_spacing=1.1
    pf.widow_control=True
    pf.keep_with_next=name.startswith('Heading') or name=='Title'
    if name=='Title':
        pp=st.element.get_or_add_pPr()
        for x in pp.findall(qn('w:pBdr')):
            pp.remove(x)
p=sec.footer.paragraphs[0]
p.alignment=1
p._p.append(el('fldSimple',instr='PAGE'))
head=sec.header.paragraphs[0]
head.alignment=2
run=head.add_run('ВТОРАЯ РЕДАКЦИЯ ДЛЯ ОБСУЖДЕНИЯ     20.12.2026')
run.font.name='Times New Roman'
run.font.size=Pt(9)
run.font.color.rgb=RGBColor.from_string('535D69')
refs=[
('Yi Liu et al., ','Quantifying Actin Filaments in Microscopic Images Using Keypoint Detection Techniques and a Fast Marching Algorithm',', ICIP (2020), разд. 3.','https://doi.org/10.1109/ICIP40778.2020.9191337'),
('Artur Speiser et al., ','Deep Learning Enables Fast and Dense Single-Molecule Localization with High Accuracy',', Nature Methods 18 (2021), 1082–1090.','https://doi.org/10.1038/s41592-021-01236-x'),
('Xizhou Zhu et al., ','Flow-Guided Feature Aggregation for Video Object Detection',', ICCV (2017), разд. 3.','https://arxiv.org/abs/1703.10025'),
('Junheum Park et al., ','Asymmetric Bilateral Motion Estimation for Video Frame Interpolation',', ICCV (2021), разд. 3.','https://arxiv.org/abs/2108.06815'),
('Osman Semih Kayhan and Jan C. van Gemert, ','On Translation Invariance in CNNs: Convolutional Layers Can Exploit Absolute Spatial Location',', CVPR (2020), разд. 3.','https://arxiv.org/abs/2003.07064')]
notes=el('footnotes')
part=XmlPart(PackURI('/word/footnotes.xml'),CT.WML_FOOTNOTES,notes,doc.part.package)
doc.part.relate_to(part,RT.FOOTNOTES)
for i,typ in [(-1,'separator'),(0,'continuationSeparator')]:
    fn=el('footnote',id=i,type=typ)
    p=el('p')
    r=el('r')
    r.append(el(typ))
    p.append(r)
    fn.append(p)
    notes.append(fn)
refs=[refs[0],
('Sebastian Duno-Miranda, David M. Warshaw and Shane R. Nelson, ','ATLAS: Machine Learning-Enhanced Filament Analysis for the In Vitro Motility Assay',', Biophysical Reports 5 (2025), 100221.','https://doi.org/10.1016/j.bpr.2025.100221'),
refs[1],refs[2],refs[3],
('Michael Tsang, Sirisha Rambhatla and Yan Liu, ','How Does This Interaction Affect Me? Interpretable Attribution for Feature Interactions',', NeurIPS 33 (2020), разд. 4.2.','https://proceedings.neurips.cc/paper/2020/hash/443dec3062d0286986e21dc0631734c9-Abstract.html'),
('Xavier Bouthillier et al., ','Accounting for Variance in Machine Learning Benchmarks',', Proceedings of Machine Learning and Systems 3 (2021).','https://arxiv.org/abs/2103.03098'),
('Lena Maier-Hein et al., ','Metrics Reloaded: Recommendations for Image Analysis Validation',', Nature Methods 21 (2024), 195–212.','https://doi.org/10.1038/s41592-023-02151-z'),
refs[4]]
def addnote(i,p):
    r=p.add_run()
    r.font.superscript=True
    r._r.append(el('footnoteReference',id=i))
    a,b,c,url=refs[i-1]
    fn=el('footnote',id=i)
    pp=el('p')
    fmt=el('pPr')
    fmt.append(el('spacing',before=0,after=40,line=228,lineRule='auto'))
    pp.append(fmt)
    for j,s in enumerate(['',' '+a+'“',b,'”'+c]):
        run=el('r')
        cfg=el('rPr')
        cfg.append(el('rFonts',ascii='Times New Roman',hAnsi='Times New Roman'))
        cfg.append(el('sz',val=19))
        if not j:
            cfg.append(el('vertAlign',val='superscript'))
        if j==2:
            cfg.append(el('color',val='184E70'))
        run.append(cfg)
        if not j:
            run.append(el('footnoteRef'))
        else:
            t=el('t')
            t.set(qn('xml:space'),'preserve')
            t.text=s
            run.append(t)
        if j==2:
            link=el('hyperlink')
            link.set(qn('r:id'),part.relate_to(url,RT.HYPERLINK,is_external=True))
            link.append(run)
            pp.append(link)
        else:
            pp.append(run)
    fn.append(pp)
    notes.append(fn)

def table(lines):
    vals=[[v.strip() for v in s.strip('|').split('|')] for s in lines if '---' not in s]
    t=doc.add_table(len(vals),len(vals[0]))
    t.autofit=False
    widths={4:[2.15,1.30,1.35,1.7],5:[1.65,1.05,1.05,1.05,1.7]}[len(vals[0])]
    border=el('tblBorders')
    for k in ['top','left','bottom','right','insideH','insideV']:
        border.append(el(k,val='single',sz=5,color='D9D9D9'))
    t._tbl.tblPr.append(border)
    for col,w in zip(t.columns,widths):
        col.width=Inches(w)
    for i,arr in enumerate(vals):
        tr=t.rows[i]._tr.get_or_add_trPr()
        tr.append(el('cantSplit'))
        if not i:
            tr.append(el('tblHeader'))
        for j,s in enumerate(arr):
            cell=t.cell(i,j)
            cell.width=Inches(widths[j])
            if not i:
                cell._tc.get_or_add_tcPr().append(el('shd',fill='E2EAF1'))
            p=cell.paragraphs[0]
            p.alignment=0 if not j else 2
            p.paragraph_format.space_before=Pt(3)
            p.paragraph_format.space_after=Pt(3)
            p.paragraph_format.keep_with_next=not i
            r=p.add_run(s)
            r.bold=not i
            r.font.size=Pt(10.5)
for s in (root/'article_v2.md').read_text(encoding='utf8').strip().split('\n\n'):
    s=s.strip()
    if not s:
        continue
    if s.startswith('|'):
        table(s.splitlines())
    elif s.startswith('!['):
        path=s.split('](')[1][:-1]
        p=doc.add_paragraph()
        p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(root/path),width=Inches(6.45))
    elif s.startswith('#'):
        lev,title=s.split(' ',1)
        doc.add_paragraph(title,['Title','Heading 1','Heading 2'][len(lev)-1])
    elif s.startswith(('Рисунок ','Таблица ')):
        p=doc.add_paragraph(s,'Caption')
        if s.startswith('Таблица'): p.paragraph_format.space_before=Pt(5)
        p.paragraph_format.keep_with_next=s.startswith('Таблица')
        p.paragraph_format.keep_together=True
    else:
        p=doc.add_paragraph()
        if p._p.getprevious() is not None and p._p.getprevious().tag==qn("w:tbl"): p.paragraph_format.space_before=Pt(6)
        for bit in re.split(r'(\[\d\])',s):
            if re.fullmatch(r'\[\d\]',bit):
                addnote(int(bit[1]),p)
            else:
                p.add_run(bit)
doc.save(root/'article_v2.docx')
