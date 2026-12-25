"""Statue photo next to our render, same height. usage: side_by_side.py PROJECT_DIR"""
import sys, pathlib; from PIL import Image
P=pathlib.Path(sys.argv[1]); R=P/"v2/renders"; H=1000
for photo, shot, out in (("front2.jpg","photo_front.png","compare_front.png"),("back.jpg","photo_back.png","compare_back.png")):
    a,b=[Image.open(x).convert("RGB") for x in (P/"reference_photos"/photo, R/shot)]; a,b=[i.resize((round(i.width*H/i.height),H),Image.LANCZOS) for i in (a,b)]; (a.paste((176,150,128),(312,530,396,622)) if photo=="front2.jpg" else None); o=Image.new("RGB",(a.width+b.width+10,H),"white"); o.paste(a,(0,0)); o.paste(b,(a.width+10,0)); o.save(R/out); print(out,o.size)
