# Convert outlined SVG to portable PDF. Avoid CFF-in-TrueType warnings in older PDF readers.
import ctypes as ct,subprocess
from pathlib import Path
R=ct.CDLL('librsvg-2.so.2');C=ct.CDLL('libcairo.so.2');G=ct.CDLL('libgobject-2.0.so.0')
P=ct.c_void_p;D=ct.c_double;S=ct.c_char_p;I=ct.c_int
def fn(lib,attr,result,*args):
 f=getattr(lib,attr);f.argtypes=list(args);f.restype=result;return f
root=Path(__file__).resolve().parent
pages=[]
for p in sorted((root/'zh').glob('*.svg')):
 h=fn(R,'rsvg_handle_new_from_file',P,S,P)(bytes(p),None);assert h
 fn(R,'rsvg_handle_set_dpi',None,P,D)(h,72)
 sf=fn(C,'cairo_pdf_surface_create',P,S,D,D)(bytes(p.with_suffix('.pdf')),864,493.2)
 ctx=fn(C,'cairo_create',P,P)(sf)
 assert fn(R,'rsvg_handle_render_cairo',I,P,P)(h,ctx)
 fn(C,'cairo_show_page',None,P)(ctx)
 fn(C,'cairo_destroy',None,P)(ctx)
 fn(C,'cairo_surface_finish',None,P)(sf)
 assert fn(C,'cairo_surface_status',I,P)(sf)==0
 fn(C,'cairo_surface_destroy',None,P)(sf)
 fn(G,'g_object_unref',None,P)(h)
 pages.append(p.with_suffix('.pdf'))
subprocess.run(['pdfunite',*pages,root/'D2_zh.pdf'],check=True)
