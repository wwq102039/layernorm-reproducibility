"""Rebuild manuscript v24 figures from the v1.0.0 data. Run extract.py first."""
from pathlib import Path
import argparse,csv,gzip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
from matplotlib.colors import ListedColormap
import numpy as np

root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--repo',type=Path,default=root.parent)
ap.add_argument('--font',default='')
args=ap.parse_args()
repo=args.repo
if args.font:
    font_manager.fontManager.addfont(args.font)
    fn=font_manager.FontProperties(fname=args.font).get_name()
else:
    fonts={v.name for v in font_manager.fontManager.ttflist}
    fn=next((k for k in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','SimHei','PingFang SC'] if k in fonts),None)
    if not fn:raise SystemExit('Supply a CJK font with --font')
plt.rcParams.update({'font.family':fn,'font.size':9.5,'axes.unicode_minus':False,
    'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.7,'ytick.major.size':2.7,
    'xtick.labelsize':8.8,'ytick.labelsize':8.8,'axes.labelsize':9.3,'axes.titleweight':'bold',
    'axes.titlesize':10,'legend.fontsize':9,'axes.edgecolor':'#83939C',
    'text.color':'#172E39','axes.labelcolor':'#172E39','xtick.color':'#213743','ytick.color':'#213743'})
teal='#125970'
amber='#BA4D22'
ink='#182F3A'
mute='#536873'
line='#DAE2E6'
light='#ECF4F6'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(fig,key):
    for ext in ['png','pdf']:
        fig.savefig(root/(key+'.'+ext),bbox_inches='tight',pad_inches=.045,dpi=420,facecolor='white')
    plt.close(fig)
def grid(a,axis='y'):
    a.set_axisbelow(True)
    a.grid(axis=axis,lw=.6,color=line)
def ecdf():
    fig,ax=plt.subplots(1,2,figsize=(6.35,2.37),sharey=True,gridspec_kw={'wspace':.11})
    rows=read('c_tolerance')
    for i,(dt,a) in enumerate(zip(('float16','bfloat16'),ax)):
        grid(a)
        for s,ls,col,label in [('low','-',amber,'旧版'),('wide','--',teal,'修复版')]:
            v=np.sort([float(r['ratio']) for r in rows if r['truth']==s and r['dtype']==dt])
            assert len(v)==960
            a.step(np.r_[.03,v,75],np.r_[0,np.arange(1,961)/9.6,100],where='post',c=col,linestyle=ls,lw=1.65,label=label)
            if s=='low':frac=(v<=1).mean()*100
        a.axvline(1,color=ink,ls=':',lw=1)
        a.scatter([1],[frac],color=amber,s=22,zorder=5,edgecolors='white',lw=.6)
        a.annotate(f'{frac:.1f}%',(1,frac),xytext=(6,-10),textcoords='offset points',color=amber,weight='bold')
        a.set_xscale('log')
        a.set_xticks([.05,.2,1,5,20,60],['0.05','0.2','1','5','20','60'])
        a.minorticks_off()
        a.set_yticks([0,25,50,75,100])
        a.set(xlim=(.03,75),ylim=(-2,104),title=('(a)  FP16','(b)  BF16')[i])
        a.set_xlabel('误差与对应容差之比的最大值（对数轴）')
    ax[0].set_ylabel('累积比例（%）')
    ax[0].legend(loc='lower right',frameon=False,handlelength=2.7,borderpad=.1)
    save(fig,'fig1')
def route():
    from collections import Counter
    with gzip.open(repo/'holdout/b.csv.gz','rt') as f:
        source=list(csv.DictReader(f))
    stats=Counter((int(r['live_calls']),r['saved_joint']==r['truth'],r['live_decision']==r['truth']) for r in source)
    assert stats=={(1,True,True):15125,(1,False,False):23,(2,True,True):144,(2,False,True):59,(2,True,False):3,(2,False,False):6}
    fig,ax=plt.subplots(figsize=(6.48,2.12))
    ax.set(xlim=(0,106),ylim=(0,34))
    ax.axis('off')
    def box(x,y,w,h,t,col=teal,bg=light,fs=9.4):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.15,rounding_size=.85",facecolor=bg,edgecolor=col,lw=.82))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',color=ink,size=fs,linespacing=1.47)
    def arrow(start,end,col=mute):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',color=col,lw=1,mutation_scale=9,shrinkA=1,shrinkB=1))
    box(.5,10.2,21,13.6,'真实上游梯度\n首次反向计算\n15,360 条',ink,'#F5F7F7')
    arrow((21.5,17),(25.2,17))
    box(25.3,10.2,22,13.6,'输入与联合评分\n是否选出相同的\n唯一最优候选？',ink,'#F5F7F7')
    for y,col,t in [(26.2,teal,'是'),(7.8,amber,'否')]:
        ax.plot([47.4,51.5,51.5],[17,17,y],lw=1,c=col)
        arrow((51.4,y),(58.1,y),col)
        ax.text(54.7,y+1.05,t,ha='center',va='bottom',color=col,size=9)
    box(58.2,20.25,22.6,12,'沿用首次判断\n15,148 条')
    box(58.2,1.8,22.6,12,'换交错上游补测\n212 条',amber,'#FCF1E9')
    arrow((80.9,26.2),(84.2,26.2),teal)
    arrow((80.9,7.8),(84.2,7.8),amber)
    box(84.3,20.25,21,12,'命中 15,125 条\n未中 23 条')
    box(84.3,1.8,21,12,'命中 203 条\n未中 9 条',amber,'#FCF1E9')
    save(fig,'fig2')
def results():
    fig,(a,b)=plt.subplots(1,2,figsize=(6.45,2.23),gridspec_kw={'width_ratios':[1.18,1],'wspace':.34})
    r=read('b_precision')
    for i,t in enumerate(r):
        x,y=int(t['single_miss']),int(t['adaptive_miss'])
        a.plot([y,x],[i,i],c='#92A6AD',lw=1.6)
        a.scatter(x,i,s=34,c=amber,marker='s',label='单次联合' if i==0 else None,zorder=4)
        a.scatter(y,i,s=38,c=teal,label='按需补测' if i==0 else None,zorder=4)
        a.text(x+1.65,i,str(x),ha='left',va='center',color=amber,size=9.1)
        a.text(y-1.65,i,str(y),ha='right',va='center',color=teal,size=9.1)
    a.set_yticks(range(4),['ViT  FP16','ViT  BF16','ConvNeXt  FP16','ConvNeXt  BF16'])
    a.set_xticks([0,10,20,30,40])
    a.set(ylim=(3.55,-.65),xlim=(-5.5,48),xlabel='未命中数（条）')
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,columnspacing=.7,handletextpad=.1,borderaxespad=0)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0)
    grid(a,'x')
    for i,t in enumerate(read('b_ci')):
        m,l,h=(float(t[k]) for k in ('gain_pp','lo','hi'))
        b.errorbar(m,i,xerr=np.array([[m-l],[h-m]]),fmt='o',capsize=3.5,c=teal,ms=5.4,elinewidth=1.5)
        b.text(.005,i-.25,t['model']+'   '+f'{m:.3f}',ha='left',va='center',size=9.1,color=ink)
        b.text(.005,i+.235,f'[{l:.4f}, {h:.4f}]',ha='left',va='center',size=8.7,color=mute)
    b.set(xlim=(-.015,.91),ylim=(1.54,-.52),xlabel='命中率增量（百分点）')
    b.set_title('按图像配对的 95% 区间',fontsize=9.5,pad=6)
    b.set_xticks([0,.2,.4,.6,.8])
    b.set_yticks([])
    b.spines['left'].set_visible(False)
    grid(b,'x')
    save(fig,'fig3')
def confusion():
    r=read('c_confusion')
    fig,axs=plt.subplots(1,2,figsize=(6.46,2.12),gridspec_kw={'width_ratios':[2,5],'wspace':.18})
    policies=['wide','R','M','low']
    for j,(a,method) in enumerate(zip(axs,['pair','joint'])):
        z={row['truth']:row for row in r if row['method']==method and row['backend']=='torch' and row['dtype']=='all'}
        keys=['wide','low'] if not j else policies+['abstain']
        data=[[int(z[k][p]) for p in keys] for k in policies]
        for i,k in enumerate(policies):
            for l,p in enumerate(keys):
                v=data[i][l]
                bg=('#E9EFF1' if v==0 else (teal if p==k else (amber if v>100 else '#F8DCCB')))
                a.add_patch(Rectangle((l-.49,i-.48),.98,.96,facecolor=bg,ec='white',lw=.4))
                a.text(l,i,f'{v:,}',ha='center',va='center',fontsize=9.4,color='white' if v>100 else (ink if v else '#60717B'))
        a.set(ylim=(3.5,-.5),xlim=(-.5,len(keys)-.5))
        a.set_xticks(range(len(keys)),['弃权' if k=='abstain' else k for k in keys])
        a.set_yticks(range(4),policies if not j else ['']*4)
        if not j:a.set_ylabel('实际保存方式')
        a.set_title(['(a)  两候选','(b)  四候选'][j],pad=6)
        a.set_xlabel('判定结果',labelpad=3)
        for s in a.spines.values():s.set_visible(False)
        a.tick_params(length=0)
    save(fig,'fig5')
def localization():
    with (repo/'patch/data/scores.csv').open(encoding='utf8') as f:
        records=[r for r in csv.DictReader(f) if r['mode']=='single']
    fig,ax=plt.subplots(1,2,figsize=(6.48,2.05),gridspec_kw={'wspace':.22,'width_ratios':[25,23]})
    for n,(a,model) in enumerate(zip(ax,['ViT','ConvNeXt'])):
        data=[r for r in records if r['model']==model]
        layers=list(dict.fromkeys(r['layer'] for r in data if not r['target']))
        L=len(layers)
        targets=['',layers[0],layers[L//2],layers[-1]]
        vals=[]
        for k in targets:
            for dt in ['fp16','bf16']:
                cur={r['layer']:r for r in data if r['target']==k and r['dtype']==dt}
                cell=[]
                for name in layers:
                    scores={s:float(cur[name][s]) for s in ('wide','R','M','low')}
                    winners=[s for s in scores if scores[s]==min(scores.values())]
                    assert winners==[cur[name]['decision']]
                    cell.append(winners[0])
                assert all(ans==('low' if name==k else 'wide') for name,ans in zip(layers,cell))
                vals.append([int(ans=='low') for ans in cell])
        a.imshow(vals,cmap=ListedColormap(['#DFEBEF',amber]),vmin=0,vmax=1,aspect='auto',interpolation='none')
        a.set_xticks([0,4,8,L//2,16,20,L-1])
        a.set_yticks([.5,2.5,4.5,6.5],['全修复','首层回退','中层回退','末层回退'] if n==0 else ['']*4)
        a.vlines(np.arange(.5,L-1,1),-.5,7.5,colors='white',lw=.52)
        a.hlines(np.arange(.5,7,2),-.5,L-.5,colors='white',lw=.7)
        a.hlines([1.5,3.5,5.5],-.5,L-.5,colors='white',lw=2.8)
        a.set_title(['(a)  ViT-B/16','(b)  ConvNeXt-Tiny'][n])
        a.set_xlabel('LayerNorm 层序号')
        a.tick_params(length=0,pad=3)
        for s in a.spines.values():s.set_visible(False)
    save(fig,'fig6')
def gain():
    r=read('c_rollback_images')
    m={k:{(t['model'],int(t['image'])):int(t['single']) for t in r if t['method']==k} for k in ['joint','adaptive','conflict']}
    fig,axes=plt.subplots(1,2,figsize=(6.46,2.15),sharey=True,gridspec_kw={'wspace':.10})
    for a,model in zip(axes,['ViT','ConvNeXt']):
        for idx,(m1,m0,lab,col,mark) in enumerate([('adaptive','joint','按需相对单次',teal,'o'),('conflict','adaptive','扩展相对按需',amber,'D')]):
            x=np.arange(20)
            y=np.array([m[m1][model,i]-m[m0][model,i] for i in range(20)])
            a.vlines(x+idx*.27-.13,0,y,lw=1.6,color=col)
            a.scatter(x+idx*.27-.13,y,marker=mark,edgecolors='white',lw=.45,s=np.where(y!=0,35,12),color=col,zorder=3,label=lab)
            for i,t in enumerate(y):
                if model=='ConvNeXt' and i in (15,16,17) and t:
                    assert t==22
                    if i==16:a.text(16,t+4,'各 +22',ha='center',va='bottom',size=8.6,color=col)
                elif t:a.text(i,t+(3.4 if t>0 else -3.4),f'{t:+}',ha='center',va='bottom' if t>0 else 'top',size=8.5,color=col)
        a.axhline(0,c='#94A7AF',lw=.85)
        a.set(xlim=(-.9,20),ylim=(-37,62),xlabel='模型内图像编号')
        a.set_title(model)
        a.set_xticks([0,5,10,15,19])
        a.set_yticks([-25,0,25,50])
        grid(a)
    axes[0].set_ylabel('定位成功数变化（组）')
    axes[0].legend(loc='upper left',fontsize=8.4,frameon=False,borderpad=0,handlelength=1,handletextpad=.3)
    save(fig,'fig7')
for f in [ecdf,route,results,confusion,localization,gain]:f()
print('Figures rebuilt.')
