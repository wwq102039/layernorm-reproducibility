"""Draw the training figure and sample transitions from the independently checkable CSVs."""
import argparse, csv, json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

def draw(folder,font):
    mpl.rcParams.update({"font.family":font,"axes.unicode_minus":False,"axes.labelsize":9,
        "axes.titlesize":9.6,"font.size":8.5,"text.color":"#162F3D","axes.labelcolor":"#162F3D",
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#84959E",
        "axes.linewidth":.6,"xtick.color":"#345361","ytick.color":"#345361",
        "xtick.major.size":2.3,"ytick.major.size":2.3,"lines.solid_capstyle":"round",
        "legend.frameon":False,"savefig.dpi":420,"svg.fonttype":"path","svg.hashsalt":"v27"})
    def read(key):
        with (folder/(key+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    curves=read("epochs")
    pairs=read("pairs")
    summary=json.loads((folder/"summary.json").read_bytes())
    def series(k,col):
        return np.array([float(r[col]) for r in curves if r["arm"]==k and r[col]]).reshape(8,-1)
    def diff(k,col):
        return np.array([float(r[col]) for r in pairs if r["compare"]=="F-"+k])
    C=["#115D76","#B64B26","#655398"]
    gray="#DBE4E7"
    names=["全修复","单层回退","全旧版"]
    def style(ax,ttl,axis="y"):
        ax.set_title(ttl,loc="left",pad=5,fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis=axis,color=gray,lw=.6)
        ax.tick_params(pad=2)
    def save(fig,key):
        fig.savefig(folder/(key+".png"),facecolor="white")
        fig.savefig(folder/(key+".svg"),metadata={"Date":None},facecolor="white")
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(6.42,3.82))
    fig.subplots_adjust(left=.094,right=.983,top=.833,bottom=.123,wspace=.31,hspace=.86)
    a,b,c,d=axes.ravel()
    epoch=np.arange(11)
    style(a,"(a)  训练交叉熵")
    style(b,"(b)  验证准确率（%）")
    style(c,r"(c)  验证交叉熵差（$\times 10^{-3}$）")
    style(d,"(d)  测试准确率差（百分点）","x")
    for j,k in enumerate("FMO"):
        kw=dict(color=C[j],lw=[1.85,1.1,.95][j],ls=["-","--",":"][j],marker=["o","s","^"][j],
                ms=[5,3.65,2.6][j],markeredgewidth=[.93,.85,.5][j],markerfacecolor="white" if j<2 else C[j])
        a.plot(epoch[1:],series(k,"train_ce").mean(axis=0),label=names[j],**kw)
        b.plot(epoch,series(k,"val_pct").mean(axis=0),**kw)
    fig.legend(*a.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,1.01),
               ncol=3,fontsize=9.2,handlelength=2.3,handletextpad=.6,columnspacing=2.5)
    a.set_ylim(0,1.43)
    a.set_yticks([0,.4,.8,1.2])
    b.set_ylim(75,94)
    b.set_yticks([76,80,84,88,92])
    for ax,left in [(a,1),(b,0),(c,0)]:
        ax.set_xticks([left,2,4,6,8,10])
        ax.set_xlim(left-.25,10.25)
        ax.set_xlabel("训练轮次",labelpad=1)
    c.axhline(0,color="#557481",lw=.8)
    d.axvline(0,color="#557481",lw=.8)
    for j,k in enumerate("MO"):
        delta=(series("F","val_ce")-series(k,"val_ce"))*1000
        c.plot(epoch,delta.mean(axis=0),color=C[j+1],marker=["s","^"][j],ms=3.1,
               markeredgewidth=.6,ls=["-","--"][j],lw=1.12,label="全修复 − "+names[j+1])
        y=1-j
        q=summary["diff"][k]["test_pp"]
        pts=diff(k,"test_pp")
        d.scatter(pts,y+.1+np.linspace(0,.28,8),s=14,color=C[j+1],linewidths=.4,
                  edgecolor="white",marker=["s","^"][j],zorder=4)
        d.errorbar(q["mean"],y-.12,xerr=q["ci"][1]-q["mean"],fmt="D",color=C[0],
                   ms=4.3,capsize=3,lw=1.45,zorder=5)
    c.set_ylim(-.46,.46)
    c.set_yticks([-.4,-.2,0,.2,.4])
    c.yaxis.set_major_formatter(mt.FormatStrFormatter("%.1f"))
    d.set_yticks([1.1,.1],["单层","全旧"])
    d.set_ylim(-.42,1.6)
    m=max(max(abs(diff(k,"test_pp")).max(),max(map(abs,summary["diff"][k]["test_pp"]["ci"]))) for k in "MO")
    m=max(.1,np.ceil(m*20-1e-8)*.05)
    d.set_xlim(-m*1.08,m*1.08)
    d.set_xticks(np.linspace(-m,m,5))
    if np.isclose(m,.15):
        d.set_xticks([-.15,-.1,-.05,0,.05,.1,.15])
        d.tick_params(axis="x",labelsize=7.6)
    d.xaxis.set_major_formatter(mt.FormatStrFormatter("%.2f"))
    d.set_xlabel("全修复减去对应配置",labelpad=1)
    save(fig,"fig14")
    fig,ax=plt.subplots(figsize=(6.42,3.02))
    fig.subplots_adjust(left=.105,right=.978,top=.812,bottom=.198)
    gains=diff("M","gained")
    loss=diff("M","lost")
    net=gains-loss
    ids=np.arange(8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=gray,lw=.6)
    ax.axhline(0,color="#345361",lw=.8)
    ax.bar(ids,gains,color=C[0],width=.48,label="错转对")
    ax.bar(ids,-loss,color=C[1],width=.48,label="对转错")
    ax.scatter(ids+.32,net,s=18,marker="D",color="#342445",zorder=7,label="净增")
    for i,g,l,n in zip(ids,gains,loss,net):
        for yy,txt,cc,va in [(g+.5,str(int(g)),C[0],"bottom"),(-l-.5,"−"+str(int(l)),C[1],"top")]:
            ax.text(i,yy,txt,color=cc,va=va,ha="center")
        ax.text(i+.39,n,f"{int(n):+d}" if n else "0",va="center",ha="left",fontsize=8.3,
                bbox=dict(facecolor="white",edgecolor="none",pad=.4))
    ax.set_xlim(-.54,7.83)
    ax.set_ylim(-max(loss)-5,max(gains)+5)
    ax.set_xticks(ids,[str(s) for s in range(2701,2709)])
    ax.set_xlabel("训练顺序种子")
    ax.set_ylabel("判对图像数的变化（张）")
    h,l=ax.get_legend_handles_labels()
    ax.legend([h[i] for i in (1,2,0)],[l[i] for i in (1,2,0)],ncol=3,loc="upper center",
              bbox_to_anchor=(.5,1.23),fontsize=9.3)
    save(fig,"transitions")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("results",type=Path)
    ap.add_argument("--font",default="Microsoft YaHei")
    a=ap.parse_args()
    draw(a.results,a.font)
