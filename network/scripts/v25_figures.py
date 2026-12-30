"""Render the new panels from reconstructed tables, without Torch or a GPU."""
from pathlib import Path
import argparse,csv
from collections import Counter
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
p=argparse.ArgumentParser()
for name in ("stats","secondary","impact","out"):
    p.add_argument("--"+name,type=Path,required=True)
p.add_argument("--font")
a=p.parse_args()
if a.font:
    font_manager.fontManager.addfont(a.font)
    font=font_manager.FontProperties(fname=a.font).get_name()
else:
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((s for s in ("Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC","PingFang SC","SimHei") if s in fonts),None)
if not font:raise SystemExit("Supply a Chinese font using --font")
a.out.mkdir(exist_ok=False,parents=True)
ink,teal,amber,line,gray="#192F3B","#125970","#B6491E","#D5DFE4","#506673"
mpl.rcParams.update({"font.family":font,"font.size":9,"axes.unicode_minus":False,"pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"axes.edgecolor":"#82969E",
    "axes.labelcolor":ink,"text.color":ink,"xtick.color":ink,"ytick.color":ink,"xtick.major.size":3,
    "ytick.major.size":2,"axes.titleweight":"bold","axes.titlesize":9.7,"legend.fontsize":8.4,
    "svg.hashsalt":"D122929","axes.axisbelow":True})
def read(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def save(f,name):
    for ext in ("png","pdf","svg"):
        meta={"CreationDate":None,"ModDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
        f.savefig(a.out/(name+"."+ext),dpi=410,bbox_inches="tight",pad_inches=.052,metadata=meta)
    plt.close(f)
def headline(ax,s):
    ax.set_title(s,loc="left",pad=8)
def main():
    f,(l,r)=plt.subplots(1,2,figsize=(6.46,1.88),gridspec_kw={"wspace":.52,"width_ratios":[1.12,1]})
    data=read(a.stats,"paired")
    headline(l,"(a)  按需补测相对单次联合的增量")
    l.set_yticks([2,1,0],["ViT","ConvNeXt","合并"])
    l.set(xlim=(-.4,17.4),ylim=(-.44,2.8),xticks=[0,4,8,12,16],xlabel="定位率差（百分点）")
    l.grid(axis="x",color=line,lw=.55)
    l.axvline(0,color=gray,lw=.9)
    for y,row in zip([2,1,0],data):
        lo,mid,hi=[float(row[k]) for k in ("lo_pp","delta_pp","hi_pp")]
        c=teal if y else amber
        l.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],color=c,fmt="o" if y else "D",lw=1.55,capsize=3,ms=4.7)
        l.text(mid,y+.18,f"{mid:.2f}",ha="center",va="bottom",color=c,weight="bold",fontsize=8.6)
    headline(r,"(b)  每张图像多定位了几次")
    r.set(xlim=(-.65,5.65),ylim=(0,48),xticks=range(6),yticks=range(0,41,10),xlabel="净增定位次数（每图 8 次回退）",ylabel="图像数")
    r.grid(axis="y",color=line,lw=.55)
    vals={(s["model"],s["image"],s["method"]):int(s["located"]) for s in read(a.stats,"images")}
    for model,col,offset in (("ViT",teal,-.19),("ConvNeXt",amber,.19)):
        counts=Counter(vals[model,str(i),"adaptive"]-vals[model,str(i),"joint"] for i in range(50))
        if min(counts)<0 or max(counts)>5:raise ValueError("Unexpected D image range")
        x=np.arange(6)+offset;y=[counts[j] for j in range(6)]
        r.bar(x,y,.36,color=col,label=model)
        for xx,yy in zip(x,y):
            if yy:r.text(xx,yy+.5,str(yy),color=col,fontsize=7.5,ha="center")
    r.legend(frameon=False,loc="upper right",borderaxespad=.15,handlelength=1.2)
    save(f,"fig8")
def contrasts():
    f,(l,r)=plt.subplots(1,2,figsize=(6.36,1.91),gridspec_kw={"wspace":.36,"width_ratios":[1,1]})
    methods={s["method"]:s for s in read(a.stats,"methods")}
    extra={(s["intervention"],s["method"]):s for s in read(a.secondary,"mixed_methods")}
    for ax,k,title in ((l,"located","(a)  唯一定位"),(r,"exact","(b)  唯一定位且类型正确")):
        headline(ax,title)
        ax.set(ylim=(-.58,2.67),xlim=(0,958),xticks=[0,200,400,600,800],xlabel="成功次数（每类 800 次）")
        ax.set_yticks([2,1,0],["公开旧版","仅均值","仅逆标准差"] if ax is l else ["","",""])
        ax.grid(axis="x",color=line,lw=.55)
        for m,c,dy in (("pair",teal,.175),("adaptive",amber,-.175)):
            count=[int(methods[m]["located_and_exact" if k=="exact" else k])]+[int(extra[j,m][k]) for j in ("R","M")]
            y=np.array([2,1,0])+dy
            ax.barh(y,count,.305,color=c,label="两候选" if m=="pair" else "四候选按需补测")
            for xx,yy in zip(count,y):
                ax.text(xx+16,yy,str(xx),ha="left",va="center",color=c,fontsize=8.6,weight="bold")
    f.legend(*l.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.50,-.38),ncol=2,frameon=False)
    save(f,"fig9")
def gradient():
    z=read(a.impact,"impact")
    f,panels=plt.subplots(1,2,figsize=(6.45,2.2),gridspec_kw={"wspace":.33})
    for fmt,ax,letter in zip(("fp16","bf16"),panels,("a","b")):
        title="("+letter+")  "+fmt.upper()
        headline(ax,title)
        ax.grid(axis="y",color=line,lw=.55)
        top=1.7 if fmt=="fp16" else 4.1
        ax.set(ylim=(-.03*top,top),xlim=(-.6,3.6),ylabel="输入梯度相对 L2 差异（%）" if ax is panels[0] else None)
        for j,arm in enumerate(("first","middle","last","rotate")):
            for model,c,off,mark in (("ViT",teal,-.19,"o"),("ConvNeXt",amber,.19,"^")):
                y=np.sort([float(r["rel_l2_pct"]) for r in z if (r["model"],r["dtype"],r["arm"])==(model,fmt,arm)])
                if len(y)!=50:raise ValueError("missing image")
                x=j+off
                rng=np.random.default_rng(122929+j)
                ax.scatter(x+rng.uniform(-.135,.135,len(y)),y,c=c,alpha=.39,marker=mark,s=7,lw=0)
                q1,mid,q3=np.quantile(y,[.25,.50,.75])
                ax.vlines(x,q1,q3,color=c,lw=2.2)
                ax.hlines(mid,x-.13,x+.13,color=ink,lw=1.5)
        ax.set_xticks(range(4),["首层","中层","末层","轮换"])
    handles=[Line2D([],[],marker=m,linestyle="none",color=c,markersize=5,label=t)
             for m,c,t in (("o",teal,"ViT"),("^",amber,"ConvNeXt"))]
    f.legend(handles=handles,frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.245))
    save(f,"gradient")
main();contrasts();gradient()
