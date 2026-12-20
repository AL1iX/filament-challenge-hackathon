from pathlib import Path
import pypdfium2 as pdf
import sys
root=Path(__file__).resolve().parent
doc=pdf.PdfDocument(root/(sys.argv[1]+'.pdf'))
out=root/'proof'
out.mkdir(exist_ok=True)
for i,page in enumerate(doc):
    txt=page.get_textpage().get_text_range()
    print(i+1,len(txt),txt[:90].replace('\r\n',' '),txt[-60:].replace('\r\n',' '))
    page.render(scale=1.0).to_pil().save(out/f'{i+1}.png')
