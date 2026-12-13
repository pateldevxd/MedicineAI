#!/usr/bin/env python3
"""Stress-test the running web app (scripts/serve_api.py on 127.0.0.1:8000) with phone-like
distortions of 100 random held-out e2e scene pairs: full 4000 px resolution, strong JPEG,
blur, dim light and a tilted camera. Each pair is uploaded through /identify (curl).

Usage: python scripts/stress_test_app.py
"""
import io, json, random, statistics as st, sys, subprocess
from PIL import Image, ImageFilter, ImageEnhance
E="datasets/pill_detection/e2e"
L=json.load(open(f"{E}/labels.json")); S={s["file"]:s for s in L["scenes"]}
random.seed(5); pairs=random.sample(L["pairs"],100)
def phone(im):  # 4000 px, like a phone camera
    s=4000/max(im.size); return im.resize((round(im.width*s),round(im.height*s)),Image.BICUBIC)
def tilt(im):
    w,h=im.size; d=0.12
    return im.transform((w,h),Image.PERSPECTIVE,(1+d,d,-d*w,0,1+d,-d*h/2,d/w,0),Image.BICUBIC)
COND={"original":(lambda im:im,95),"phone 4000px":(phone,90),"jpeg q30":(lambda im:im,30),
      "blur r2":(lambda im:im.filter(ImageFilter.GaussianBlur(2)),95),"dim 45%":(lambda im:ImageEnhance.Brightness(im).enhance(0.45),95),
      "tilted camera":(tilt,95)}
for name,(fn,q) in COND.items():
    top1=top5=0; ms=[]
    for a,b in pairs:
        files={}
        for k,f in (("front",a),("back",b)):
            out=f"/tmp/stress_{k}.jpg"; fn(Image.open(f"{E}/images/{f}").convert("RGB")).save(out,"JPEG",quality=q); files[k]=out
        r=json.loads(subprocess.run(["curl","-s","-F",f"front=@{files['front']}","-F",f"back=@{files['back']}","127.0.0.1:8000/identify"],capture_output=True,text=True).stdout)
        ids=[x["pilltype_id"] for x in r["results"]]; t=S[a]["pilltype_id"]
        top1+=ids[0]==t; top5+=t in ids; ms.append(r["elapsed_ms"])
    print(f"{name:14s} top1 {top1}/100  top5 {top5}/100  median {st.median(ms):.0f} ms",flush=True)
