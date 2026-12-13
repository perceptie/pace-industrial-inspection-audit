"""Render the four editable figures with LibreOffice, preserving text in PDF."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import tempfile
import pymupdf

ROOT = Path(__file__).resolve().parent
NAMES = ('fig1_scene','fig2_contract','fig8_feedback','graphical_abstract')


def render(path, target):
    program = os.environ.get("SOFFICE") or shutil.which("soffice") or shutil.which("libreoffice")
    if not program:
        raise FileNotFoundError("Set SOFFICE to the LibreOffice executable")
    files={}
    for name in NAMES:
        source=path/(name+'.pptx')
        if name=='graphical_abstract' and (path/'Graphical_Abstract.pptx').is_file():
            source=path/'Graphical_Abstract.pptx'
        if not source.is_file():
            raise FileNotFoundError(source)
        files[name]=source
    with tempfile.TemporaryDirectory(prefix="pace-render-") as tmp:
        scratch = Path(tmp).resolve()
        subprocess.run([program, '-env:UserInstallation='+(scratch/'profile').as_uri(), '--headless',
                        '--convert-to', 'pdf:impress_pdf_Export:{"Quality":{"type":"long","value":"96"}}',
                        '--outdir',str(scratch),*map(str,files.values())],check=True)
        for name in NAMES:
            with pymupdf.open(scratch/files[name].with_suffix('.pdf').name) as src, pymupdf.open() as dst:
                if len(src) != 1 or not src[0].get_text().strip():
                    raise ValueError(name)
                rect=src[0].rect
                page=dst.new_page(width=rect.width,height=rect.height)
                page.show_pdf_page(rect,src,0)
                dst.save(target/(name+'.pdf'),garbage=4,deflate=True,no_new_id=True)
                if name=='graphical_abstract':
                    # Preserve the 5:2 aspect ratio at 300 pixels per inch.
                    scale=2500/rect.width
                    pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False)
                    pix.set_dpi(300,300)
                    pix.save(target/(name+'.png'))


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=ROOT if (ROOT/'fig1_scene.pptx').exists() else ROOT.parent)
    cli.add_argument('--out',type=Path,default=ROOT)
    a=cli.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    render(a.source.resolve(),a.out.resolve())
