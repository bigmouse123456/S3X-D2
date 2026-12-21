set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON:-python3}" figures.py > render.log 2>&1 || { tail -25 render.log; exit 1; }
"${PYTHON:-python3}" - <<'PY'
from PIL import Image
import glob
for lang in ('zh','en'):
 files=sorted(glob.glob(lang+'/*.png'))
 out=Image.new('RGB',(1500,4*286),'white')
 for i,f in enumerate(files):
  im=Image.open(f).convert('RGB');im.thumbnail((500,286));out.paste(im,(i%3*500,i//3*286))
 out.save(lang+'.jpg',quality=91)
PY
"${PYTHON:-python3}" zh_pdf.py
