from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def font(n):
    for name in ("C:/Windows/Fonts/arial.ttf",):
        try: return ImageFont.truetype(name,n)
        except OSError: pass
    return ImageFont.load_default()
def on_white(p):
    im=Image.open(p).convert("RGBA"); b=Image.new("RGBA",im.size,(255,255,255,255)); b.alpha_composite(im); return b.convert("RGB")
ORIG=[("O1","idle__neutral","imports/full/idle__neutral.png","idle","neutral",True),("O2","idle__smile","imports/full/idle__smile.png","idle","smile",False),("O3","idle__surprise","imports/full/idle__surprise.png","idle","surprise",False),("O4","wave__neutral","imports/full/wave__neutral.png","wave","neutral",False),("O5","wave__smile","imports/full/wave__smile.png","wave","smile",False),("O6","wave__surprise","imports/full/wave__surprise.png","wave","surprise",False)]
REV=[("R1","review idle","examples/review/candidates/idle.png","idle","neutral"),("R2","review wave smile","examples/review/candidates/wave-smile.png","wave","smile"),("R3","review wave surprise","examples/review/candidates/wave-surprise.png","wave","surprise")]
DER=[("D1","matte idle alpha","examples/original/runs/demo/matte/idle__neutral.png","same O1 alpha"),("D2","sleeve after","examples/original/runs/demo/review/acceptance/sleeve_after_white.png","same O1 corrected sleeve"),("D3","review combo sample","examples/review/runs/review/review/combos/standard__down__up__smile__none.png","shared parts 320")]
base=ROOT/"examples"/"original"; entries=[]
for i,n,rel,po,ex,ok in ORIG:
    p=base/rel
    with Image.open(p) as im: entries.append({"id":i,"group":"sora-832","name":n,"path":str(p.relative_to(ROOT)),"width":im.width,"height":im.height,"sha256":sha(p),"pose":po,"expression":ex,"generator":"examples/original/imports/full/make_original.py","reproducible":ok,"provenance":"current make_original.py writes this file" if ok else "solid-colour placeholder card; O2-O6 contain no character art","training_use":"candidate" if ok else "placeholder; unusable"})
for i,n,rel,po,ex in REV:
    p=ROOT/rel
    with Image.open(p) as im: entries.append({"id":i,"group":"compat-review-320","name":n,"path":rel,"width":im.width,"height":im.height,"sha256":sha(p),"pose":po,"expression":ex,"generator":"examples/review/make_sample.py -> tachiemaker.compat_sample","reproducible":True,"provenance":"composed from shared compat parts, not the 832 sora original","training_use":"review only (wrong resolution/design)"})
for i,n,rel,note in DER:
    p=ROOT/rel
    with Image.open(p) as im: entries.append({"id":i,"group":"derived","name":n,"path":rel,"width":im.width,"height":im.height,"sha256":sha(p),"pose":"","expression":"","generator":note,"reproducible":True,"provenance":note,"training_use":"do not count as independent"})
combos=sorted(p for p in (ROOT/"examples/review/runs/review/review/combos").glob("*.png") if not p.name.startswith("sheet_")); r12=sorted(p for p in (ROOT/"examples/review/runs/review12/review/combos").glob("*.png") if not p.name.startswith("sheet_")); r48=sorted((ROOT/"examples/review_export/sets/verify-48/png").glob("*.png")) if (ROOT/"examples/review_export").exists() else []
exact={}
for e in entries: exact.setdefault(e["sha256"],[]).append(e["path"])
dup={k:v for k,v in exact.items() if len(v)>1}
orig=Image.open(base/"imports/full/idle__neutral.png").convert("RGB"); cmp=[]
for i,n,rel,_,_ in REV:
    rev=Image.open(ROOT/rel).convert("RGB"); res=orig.resize(rev.size,Image.Resampling.LANCZOS); mae=float(np.abs(np.asarray(res,dtype=np.int16)-np.asarray(rev,dtype=np.int16)).mean()); cmp.append({"review":i,"mean_abs_diff_vs_resized_sora":round(mae,2)})
summary={"sora_832_images":6,"sora_832_valid":1,"sora_832_placeholders":5,"review_320_images":3,"review_48_composites":len(combos),"review12_subset":len(r12),"review_export_duplicates":len(r48),"independent_hand_drawn_sources":0,"proper_holdout_originals":0,"provisional_pose_holdout":"none; only O1 is valid, so no pose/background holdout","exact_duplicate_groups":dup,"review_vs_sora_resized":cmp}
(OUT/"inventory.json").write_text(json.dumps({"summary":summary,"entries":entries},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
cells=[]
for i,n,rel,po,ex,ok in ORIG: cells.append((i,n,base/rel,"sora 832 | "+("VALID source" if ok else "PLACEHOLDER, not art")))
for i,n,rel,po,ex in REV: cells.append((i,n,ROOT/rel,"compat review 320 | derived, not sora"))
for i,n,rel,note in DER: cells.append((i,n,ROOT/rel,"derived | not independent"))
cw,ch,lh,gap=290,390,66,14; cols=4; rows=3
sheet=Image.new("RGB",(cols*(cw+gap)+gap,70+rows*(ch+lh+gap)+gap),(247,244,238)); d=ImageDraw.Draw(sheet); d.text((20,18),"SORA training-material inventory: sora 832 vs compat review 320 vs derived",fill=(30,30,30),font=font(22))
for k,(sid,name,p,note) in enumerate(cells):
    im=on_white(p); im.thumbnail((cw,ch),Image.Resampling.LANCZOS); x=gap+(k%cols)*(cw+gap); y=70+(k//cols)*(ch+lh+gap); sheet.paste(im,(x+(cw-im.width)//2,y+(ch-im.height)//2)); d.text((x+4,y+ch+3),f"{sid} {name}",fill=(20,20,20),font=font(15)); d.text((x+4,y+ch+22),note,fill=((170,40,40) if note.startswith("sora 832 | PLACEHOLDER") else (70,70,70)),font=font(12)); d.text((x+4,y+ch+40),f"{im.width}x{im.height} displayed",fill=(100,100,100),font=font(11))
sheet.save(OUT/"comparison_sheet.png")
sora=Image.open(base/"imports/full/idle__neutral.png").convert("RGB"); compat=on_white(ROOT/"examples/review/candidates/idle.png"); sc=sora.crop((275,145,565,590)); cc=compat.crop((70,35,255,285)); sc.thumbnail((430,520),Image.Resampling.LANCZOS); cc.thumbnail((430,520),Image.Resampling.LANCZOS)
pin=on_white(ROOT/"examples/review/runs/review/review/combos/standard__down__down__smile__pin.png").crop((145,35,245,145)).resize((180,198),Image.Resampling.LANCZOS); fs=Image.new("RGB",(980,760),(247,244,238)); fd=ImageDraw.Draw(fs); fd.text((20,16),"Sora actual (832) vs compat review (320): fixed-feature decision",fill=(30,30,30),font=font(21)); fs.paste(sc,(30,90)); fs.paste(cc,(500,90)); fd.text((30,620),"SORA actual 832: long navy twin-tail + straight bangs",fill=(20,20,20),font=font(15)); fd.text((30,643),"blue eyes | ivory jacket, 3 buttons, navy skirt",fill=(20,20,20),font=font(15)); fd.text((30,666),"red neck ribbon | NO brass star pin",fill=(160,60,60),font=font(15)); fd.text((500,620),"COMPAT review 320: short navy bob",fill=(20,20,20),font=font(15)); fd.text((500,643),"blue eyes | ivory jacket, navy skirt",fill=(20,20,20),font=font(15)); fd.text((500,666),"brass star hair pin | NOT the 832 sora",fill=(160,60,60),font=font(15)); fs.paste(pin,(760,380)); fd.text((760,585),"320 review pin option",fill=(90,45,35),font=font(12)); fd.text((30,710),"sora settings: short navy bob / amber eyes / ivory jacket two buttons / brass star pin left collar",fill=(90,45,35),font=font(13)); fd.text((30,732),"Mismatch: hair, eye color, button count, ornament. Resolve before training; do not mix the two designs.",fill=(90,45,35),font=font(13)); fs.save(OUT/"feature_sheet.png")
print(json.dumps(summary,ensure_ascii=False,indent=2))
