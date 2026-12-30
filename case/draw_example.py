"""Draw Figure 1 (D group). Requires Pillow and Microsoft YaHei or equivalent CJK fonts."""
import csv,argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
def draw(folder,regular,bold):
    with (folder/"example.csv").open(encoding="utf8") as f:
        data=list(csv.DictReader(f))
    assert len(data)==25
    S=6
    ww,hh=454,111
    im=Image.new("RGB",(ww*S,hh*S),"white")
    d=ImageDraw.Draw(im)
    navy="#162F3D"
    teal="#125970"
    amber="#BC4B20"
    gray="#516A77"
    pale="#E5EDF1"
    def label(x,y,txt,size=9,col=navy,weight=False,anchor="lm"):
        f=ImageFont.truetype(str(bold if weight else regular),round(size*S))
        d.text((round(x*S),round(y*S)),txt,font=f,fill=col,anchor=anchor)
    def rect(x0,y0,x1,y1,col):
        d.rectangle(tuple(round(p*S) for p in (x0,y0,x1,y1)),fill=col)
    def line(x0,y0,x1,y1,col,width=.6):
        d.line(tuple(round(p*S) for p in (x0,y0,x1,y1)),fill=col,width=round(S*width))
    def pos(i):return 63.5+i*12.45
    label(0,7,"检查方式",9,gray,True)
    label(379,7,"所指位置",9,gray,True)
    for j in range(25):
        x=pos(j)
        if j in (0,5,11,15,20,24):
            label(x,7,str(j),8.4,amber if j==11 else teal if j==24 else gray,j in (11,24),"mm")
    line(0,16,451,16,"#9FB3BE")
    for j,(name,method) in enumerate((("实际回退","saved"),("固定容差","tolerance"),("单次联合","joint"),("按需补测","adaptive"))):
        y=28+j*18.8
        label(0,y,name,9.25,teal if j==3 else navy,j==3)
        flags=[]
        for i,z in enumerate(data):
            assert int(z['layer'])==i and z[method]!='abstain'
            x=pos(i)
            flag=(z[method]!="float32") if not j else (z[method]!="wide")
            fill=pale
            if flag:
                flags.append(str(i))
                fill=teal if int(z["target"])==i else amber
            rect(x-5.4,y-5.7,x+5.4,y+5.7,fill)
            if flag and fill==amber:
                line(x-2.6,y-2.6,x+2.6,y+2.6,"white",1.0)
                line(x+2.6,y-2.6,x-2.6,y+2.6,"white",1.0)
            if flag and fill==teal:
                rect(x-2.1,y-2.1,x+2.1,y+2.1,"white")
        label(379,y,"、".join(flags)+" 号" if flags else "无告警",9.25,teal if j==3 else navy,j==3)
    line(0,95,451,95,"#C5D2D9")
    label(0,103,"每列代表一个层归一化位置",8.6,gray)
    rect(212,99,220,107,teal);rect(214.4,101.4,217.6,104.6,"white")
    label(225,103,"实际回退位置",8.6)
    rect(313,99,321,107,amber);line(315,101,319,105,"white",.8);line(319,101,315,105,"white",.8)
    label(326,103,"误报",8.6)
    rect(378,99,386,107,pale);label(391,103,"未标出",8.6)
    im.save(folder/"fig1.png",dpi=(432,432))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--regular",default="msyh.ttc")
    p.add_argument("--bold",default="msyhbd.ttc")
    a=p.parse_args()
    draw(a.folder,a.regular,a.bold)
