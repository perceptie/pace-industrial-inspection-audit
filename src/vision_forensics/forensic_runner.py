from runtime import *
import runpy
from PIL import Image
# Run the archived exact-pair/SSIM/contact-sheet implementation with the fresh inputs.
code=(OUT/'code'/'a.py').read_text()
setup="V=Path(os.environ.get('PACE_V2_ROOT', Path(__file__).resolve().parents[2]))/'inputs/release/vision'"
assert setup in code
code=code.replace(setup,"V=Path(__file__).resolve().parents[1]")
code=code.replace("V/'data'","V.parents[1]/'data'")
os.chdir(OUT/'forensics')
exec(compile(code,str(OUT/'code'/'a.py'),'exec'),{'__name__':'__main__','__file__':str(OUT/'code'/'a.py')})
a=read(OUT/'forensics'/'a_base.json')
for ds, b in a['datasets'].items():
    d=read(OUT/'forensics'/f'{ds}_suspects.json.gz')
    b['fit_train_cross_split_suspects']={k:{'image_pairs':v['pairs'],'test_units':len(v['test_near']),'train_units':len(v['train_near'])} for k,v in d['regimes'].items()}
a['contact_sheet']='inspecsafe_near_dup_contact_sheet.png'
dump(OUT/'forensics'/'exp_a_visual_forensics.json',a)
