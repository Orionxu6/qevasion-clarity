"""Create publication-resolution figures from the text-free course results.

Usage:  NLP_FONT_DIR=... python -m study.plots data
Set the optional directory to a folder holding Noto Sans SC fonts.
"""
from pathlib import Path
import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from .audit import read,js
from src.common import RESULTS,CLARITY,EVASION

INK="#152e4e"
BLUE="#255e96"
TEAL="#007a76"
GOLD="#bd651e"
ROSE="#ac4045"
MID="#455d75"
SOFT="#ebf1f6"
RULE="#cbd7e1"
BG="#f6f9fb"
PALETTE=(BLUE,TEAL,GOLD)
LABELS=["明确回答","模糊回答","明确不答"]
FINE=["显式回答","隐式回答","回避","泛泛而谈","转移焦点","部分回答","拒绝回答","声称不知","请求澄清"]
MAPPING=[0,1,1,1,1,1,2,2,2]
FONT=None

def setup():
    global FONT
    if os.getenv("NLP_FONT_DIR"):
        for f in Path(os.environ["NLP_FONT_DIR"]).rglob("*"):
            if f.suffix.lower() in (".ttf",".otf",".ttc"):fm.fontManager.addfont(str(f))
    names={p.name for p in fm.fontManager.ttflist}
    FONT=next((name for name in ["Noto Sans SC","Noto Sans CJK SC","Source Han Sans SC",
               "Microsoft YaHei","PingFang SC","SimHei","WenQuanYi Micro Hei"] if name in names),None)
    if not FONT:raise RuntimeError("Need a CJK font, e.g. set NLP_FONT_DIR to a directory of Noto Sans SC font files.")
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":[FONT,"DejaVu Sans"],"font.size":10.6,
                       "axes.edgecolor":RULE,"axes.linewidth":.7,"axes.labelcolor":MID,"axes.labelsize":10,
                       "xtick.color":MID,"ytick.color":MID,"xtick.labelsize":9.5,"ytick.labelsize":9.5,
                       "axes.unicode_minus":True,"xtick.major.size":0,"ytick.major.size":0,
                       "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
                       "axes.titleweight":"bold","axes.titlesize":11,"legend.frameon":False,
                       "axes.titlecolor":INK,"svg.fonttype":"none","pdf.fonttype":42})

def save(fig,dest,name,preview=False):
    dest.mkdir(parents=True,exist_ok=True)
    for suffix,dpi in (("png",360),("pdf",260)):
        fig.savefig(dest/(name+"."+suffix),dpi=dpi,facecolor="white",bbox_inches=None,
                    metadata={"Creator":"Study plots"} if suffix=="pdf" else None)
    if preview:
        (dest/"preview").mkdir(exist_ok=True)
        fig.savefig(dest/"preview"/(name+".png"),dpi=135,facecolor="white",bbox_inches=None)
    plt.close(fig)

def tt(ax,x,y,s,color=INK,size=10.5,strong=False,align="left",**kw):
    return ax.text(x,y,s,ha=align,va="center",color=color,weight="bold" if strong else "normal",fontsize=size,**kw)
def axisoff(fig,xlim,ylim):
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=xlim,ylim=ylim)
    ax.set_axis_off()
    return ax
def legend_dot(fig,pos,text,color,size=10):
    fig.text(pos[0],pos[1],"●",transform=fig.transFigure,va="center",fontsize=9,color=color)
    fig.text(pos[0]+.027,pos[1],text,transform=fig.transFigure,va="center",fontsize=size,color=MID)

def labels(a,b):
    fig=plt.figure(figsize=(6.65,4.30))
    ax=axisoff(fig,(-.279,1.09),(-.17,14.46))
    names=[*LABELS,*FINE]
    h=np.r_[12.88,11.88,10.88,np.arange(8.47,-.4,-1)]
    # Two aligned linear scales, one shared order. Counts stay visible even for rare labels.
    for x,top,n in [(0,"训练池",len(a)),(.55,"课程测试",len(b))]:
        tt(ax,x,13.93,f"{top} · {n:,} 条",BLUE if x==0 else TEAL,10.8,True)
    tt(ax,-.25,13.93,"三类清晰度",INK,10.8,True)
    for x in [13.37,10.23]:
        ax.hlines(x,-.25,1.067,color=RULE,lw=.95)
    tt(ax,-.25,9.53,"九类策略",INK,10.8,True)
    for i,y in enumerate(h):
        tt(ax,-.25,y,names[i],INK if i<3 else MID,10.2,i<3)
        for j,data in enumerate([a,b]):
            c=[BLUE,TEAL][j]
            s=i-3
            n=((data.gold==CLARITY[i]) if i<3 else (data.fine==EVASION[s])).sum()
            p=n/len(data)
            left=j*.55
            ax.barh(y,.29,height=.36,left=left,color=SOFT,zorder=1)
            ax.barh(y,p*.29,height=.36,left=left,color=c,zorder=2)
            tt(ax,left+.402,y,f"{n:,}",INK,9.6,align="right")
            tt(ax,left+.51,y,f"{100*p:.1f}%",c,9.4,align="right")
    return fig

def lengths(a,b):
    fig=plt.figure(figsize=(6.65,2.88))
    for k,(key,limit,ticks) in enumerate([("q_words",30,[0,10,20,30]),("a_words",800,[0,200,400,600,800])]):
        x0=.164 if k==0 else .602
        ax=fig.add_axes([x0,.147,.361,.635])
        ax.set_xlim(0,limit)
        ax.set_xticks(ticks)
        ax.set_ylim(-.43,2.52)
        ax.set_yticks([2,1,0],LABELS if k==0 else ["","",""])
        ax.grid(axis="x",color=SOFT,lw=1,linestyle="-",zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis='y',pad=9,labelsize=10)
        ax.tick_params(axis='x',pad=6,labelsize=9)
        fig.text(x0,.875,("问题词数","回答词数")[k],weight="bold",fontsize=11.5)
        for i,lab in enumerate(CLARITY):
            for df,c,offset in [(a,BLUE,.145),(b,TEAL,-.145)]:
                p,q,r=df.loc[df.gold==lab,key].quantile([.1,.5,.9])
                y=2-i+offset
                ax.hlines(y,p,r,lw=2,color=c,alpha=.7,zorder=1)
                ax.scatter([q],[y],s=33,color=c,edgecolor="white",lw=.55,zorder=3)
        for y in (.5,1.5):ax.axhline(y,color=RULE,lw=.7,ls=":",zorder=0)
    legend_dot(fig,(.732,.897),"训练池",BLUE,9.2)
    legend_dot(fig,(.862,.897),"测试",TEAL,9.2)
    return fig

def source_panel(a,b):
    fig=plt.figure(figsize=(6.65,2.75))
    ax=axisoff(fig,(-.29,1.05),(-.2,4.98))
    tt(ax,-.26,4.42,"拟合与验证按访谈互斥，课程测试仍有同源样本",INK,11.7,True)
    vals=[[a.fit_interview.sum(),a.val_interview.sum(),0],
          [b.fit_interview.sum(),(~b.fit_interview&b.val_interview).sum(),(~b.fit_interview&~b.val_interview).sum()]]
    colors=[BLUE,GOLD,TEAL]
    for y,name,r in [(3.13,"训练池",vals[0]),(1.91,"课程测试",vals[1])]:
        tt(ax,-.26,y,name,INK,10.6,True)
        tt(ax,-.03,y,f"{sum(r):,}",MID,10,align="right")
        x=0
        for n,color in zip(r,colors):
            if n==0:continue
            w=n/sum(r)
            ax.barh(y,w,.78,left=x,color=color,lw=.7,edgecolor="white")
            tt(ax,x+.5*w,y,str(n) if w<.23 else f"{n:,}  ({100*w:.1f}%)","white",9.8,True,"center")
            x+=w
    for x,name,color in zip([-.26,.125,.485],["拟合集出现过","仅验证集出现过","拟合与验证均未出现"],colors):
        ax.scatter([x+.017],[.56],s=55,c=color,marker="s")
        tt(ax,x+.055,.56,name,MID,9.7)
    return fig

def data_plots(root,out,preview):
    a=read(root/"checks/qe_pool_metadata.csv")
    b=read(root/"checks/qe_test_metadata.csv")
    for f,name in [(labels,"labels"),(lengths,"lengths"),(source_panel,"source")]:
        save(f(a,b),out,name,preview)
        print("Wrote",name)

def cm_figure(root):
    colors=LinearSegmentedColormap.from_list("byrow",["#f2f6f9","#bbd9e5","#3676a1","#123d65"])
    data=read(root/"tables/confusion.csv")
    fig=plt.figure(figsize=(6.65,2.35))
    ax=axisoff(fig,[0,100],[0,100])
    winner=js(root/"tables/choice_main.json")
    a=winner["representative"]
    rep="首窗双头" if (winner["winner"],winner["key"])==("first","direct") else "验证优胜"
    for x0,title,model in [(14.9,"词袋与逻辑回归","tfidf_ng12_bal"),(58.9,f"{rep} · 种子 {a}","main_representative")]:
        m=data.loc[data.name==model].pivot(index="gold",columns="pred",values="n").loc[CLARITY,CLARITY]
        assert m.sum(axis=1).tolist()==[79,206,23]
        tt(ax,x0+19.95,93,title,INK,12,True,"center")
        for j,s in enumerate(LABELS):tt(ax,x0+6.65+13.3*j,78,s,MID,10,False,"center")
        for i,s in enumerate(LABELS):
            y=59.8-23.5*i
            if x0<20:tt(ax,13.2,y,s,MID,10.5,False,"right")
            for j in range(3):
                raw=m.iloc[i,j]
                p=raw/m.iloc[i].sum()
                x=x0+13.3*j
                ax.add_patch(plt.Rectangle((x,y-11.25),12.9,22.5,fc=colors(p),lw=0))
                tc="white" if p>.56 else INK
                tt(ax,x+6.45,y+4.6,str(raw),tc,12,True,"center")
                tt(ax,x+6.45,y-5.5,f"{p:.1%}",tc if p>.56 else MID,9,False,"center")
    return fig

def check_deltas(root):
    tab=read(root/"tables/qe_comparisons.csv")
    base=tab[tab.block=="all"].set_index(["a","b"])
    rows=[("首窗双头","词袋问答","first_direct","tfidf_ng12_bal"),
          ("首窗双头","普通单头","first_direct","single_direct"),
          ("加权单头","普通单头","weighted_direct","single_direct"),
          ("标准双头","普通单头","dual_direct","single_direct"),
          ("普通单头","只看回答","single_direct","answer_direct"),
          ("四窗双头","首窗双头","chunk_direct","first_direct"),
          ("每窗重放问题","四窗双头","repeat_direct","chunk_direct")]
    fig=plt.figure(figsize=(6.65,2.95))
    ax=axisoff(fig,[-1,101],[0,9.2])
    transform=lambda v:42+38.5*(v+.1)/.42
    tt(ax,0,8.74,"实验设置",INK,10.5,True)
    tt(ax,22,8.74,"参照",INK,10.5,True)
    tt(ax,61.25,8.74,"宏 F1 差值与 95% 区间",INK,10.5,True,"center")
    tt(ax,99,8.74,"差值",INK,10.5,True,"right")
    ax.hlines(8.19,0,100,lw=.85,color=RULE)
    for mark in (-.1,0,.1,.2,.3):
        xx=transform(mark)
        ax.vlines(xx,1,8.15,lw=.9 if not mark else .5,color=MID if not mark else RULE,
                  linestyles="-" if not mark else ":")
        t="0" if mark==0 else f"{mark:.1f}".replace("-","−")
        tt(ax,xx,.44,t,MID,9,False,"center")
    for i,(a,b,k,r) in enumerate(rows):
        z=base.loc[k,r]
        y=7.57-i
        if i:ax.hlines(y+.5,0,100,color=SOFT,lw=.7,zorder=-1)
        tt(ax,0,y,a,INK,10.4)
        tt(ax,22,y,b,MID,10.3)
        col=TEAL if z.macro_lo>0 or z.macro_hi<0 else BLUE
        x0,x1,mid=[transform(v) for v in [z.macro_lo,z.macro_hi,z.macro_delta]]
        ax.hlines(y,x0,x1,color=col,lw=1.5)
        ax.vlines([x0,x1],y-.12,y+.12,color=col,lw=1)
        ax.plot(mid,y,"o",color=col,ms=6.3,mec="white",mew=.65)
        tt(ax,99,y,f"{z.macro_delta:+.3f}".replace("-","−"),col,10.7,True,"right")
    return fig

def recall_shift(root):
    data=read(root/"tables/readouts.csv")
    d=data[data.setting=="dual"].set_index("decoder")
    fig=plt.figure(figsize=(6.65,2.07))
    ax=axisoff(fig,[-1,101],[0,100])
    legend_dot(fig,(.26,.915),"最大策略映射",BLUE,10)
    legend_dot(fig,(.59,.915),"同父类概率加总",TEAL,10)
    xx=lambda v:19+v*84
    for v in [0,.2,.4,.6,.8]:
        ax.vlines(xx(v),11.8,79,lw=.65,color=RULE,zorder=0)
        tt(ax,xx(v),5.6,f"{v:.0%}",MID,9.5,False,"center")
    for i,name in enumerate(LABELS):
        y=69-24*i
        col="r_"+str(i)
        a,b=d.loc["max",col],d.loc["sum",col]
        tt(ax,0,y,name,INK,11)
        ax.plot([xx(a),xx(b)],[y,y],lw=2.6,color="#b2c1cc",zorder=1)
        for v,c,offset in [(a,BLUE,-1 if a<b else 1),(b,TEAL,1 if a<b else -1)]:
            x=xx(v)
            ax.plot(x,y,"o",color=c,ms=8.3,mec="white",mew=.7,zorder=2)
            tt(ax,x+offset*2,y,f"{v:.1%}",c,10.8,True,"right" if offset<0 else "left",
               bbox=dict(pad=.2,fc="white",ec="none"))
    return fig

def main_plots(root,out,preview):
    for f,name in [(cm_figure,"confusion"),(check_deltas,"deltas"),(recall_shift,"recall")]:
        save(f(root),out,name,preview)
        print("Wrote",name)


def field_cut(root):
    m=read(root/"origin/test.csv").set_index("uid")
    q=m.loc["test-13"]
    family=m[m.right_input==q.right_input]
    assert len(family)==4 and family.keep_input.nunique()==4
    assert [q.source,q.body,q.marker,q.target]==[182,396,5,14]
    fig=plt.figure(figsize=(6.65,2.85))
    ax=axisoff(fig,[-1,101],[0,100])
    x0=19.5
    scale=79.5/(q.total-2)
    x=lambda v:x0+scale*v
    rule=x(510)
    tt(ax,0,94,"编号 test-13",INK,10.2,True)
    tt(ax,x0,94,"按正文词元数绘制，另留两个位置给起止标记",MID,9.6)
    tt(ax,rule,94,"510 词元",GOLD,10,True,"center")
    ax.vlines(rule,8.0,88,color=GOLD,lw=1,linestyles=(0,(3,2)),zorder=2)
    rows=[("原始拼接",76,q.body,True),("从右截断",56,510-q.source,False),
          ("保留子问题",36,510-q.source-q.marker-q.target,True),
          ("等长遮蔽",16,510-q.source-q.marker-q.target,True)]
    for i,(lab,y,visible,suffix) in enumerate(rows):
        tt(ax,0,y,lab,INK,10.5)
        for v,v2,col,txt in [(0,q.source,BLUE,f"提问段  {q.source}"),
                       (q.source,q.source+visible,TEAL,f"回答  {visible}")]:
            ax.add_patch(plt.Rectangle((x(v),y-6.8),x(v2)-x(v),13.6,fc=col,ec="white",lw=.55))
            tt(ax,(x(v)+x(v2))/2,y,txt,"white",10,False,"center")
        if suffix:
            a=q.source+visible
            ax.add_patch(plt.Rectangle((x(a),y-6.8),scale*(q.marker+q.target),13.6,
                                        fc=MID if i==3 else GOLD,ec="white",lw=.5))
        if i==1:tt(ax,rule+1.4,y,"无末段",ROSE,9.5)
        if i in (2,3):tt(ax,rule+1.4,y,"标记 + 遮罩" if i==3 else "标记 + 目标",
                                     MID if i==3 else GOLD,9.1)
    return fig

def input_plots(root,out,preview):
    save(field_cut(root),out,"fieldcut",preview)
    print("Wrote fieldcut")


def question_plot(root,out,preview):
    info=js(root/"checks/shuffle.json")
    if not info["has_paraphrases"]:
        print("Matched plots require the optional paraphrase supplement")
        return
    d=read(root/"tables/shuffle.csv").set_index(["name","block"])
    options=[("lr_question","问题词袋"),("lr_qa","问答词袋"),("answer_direct","仅回答单头"),
             ("single_direct","普通单头"),("first_direct","首窗双头"),
             ("p0_single_direct","配对组批"),("p1_single_direct","配对加权"),("p2_single_direct","交换排序")]
    assert info["usable"]==296 and info["matched"]==37
    fig=plt.figure(figsize=(7.0,3.29))
    ax=axisoff(fig,(0,100),(0,100))
    tt(ax,0,95,"改判率",INK,11,True)
    tt(ax,18,95,"同一批 37 条记录",INK,10.6,True)
    tt(ax,78,95,"全部 296 条记录",INK,10.6,True)
    tt(ax,53.3,85,"同义",BLUE,9.7,True,"center")
    tt(ax,66.5,85,"换问",TEAL,9.7,True,"center")
    tt(ax,82.8,85,"换问",TEAL,9.7,True,"center")
    tt(ax,95.1,85,"总变差",INK,9.6,True,"center")
    ax.plot([75.2,75.2],[2.0,98],color=RULE,lw=.7)
    for x in range(0,101,50):
        xx=18+x*.27
        tt(ax,xx,85,f"{x}%",MID,8.8,False,"center")
        ax.vlines(xx,1,80,color=RULE,linestyle=(0,(1.3,2.2)),lw=.7)
    for idx,(name,label) in enumerate(options):
        y=74-9.6*idx
        a,b,c=[d.loc[(name,k)] for k in ("matched_same","matched_permuted","all")]
        if idx==4:ax.add_patch(plt.Rectangle((0,y-4.65),100,9.3,fc="#e5f4f2",ec="none",zorder=-1))
        tt(ax,0,y,label,INK,9.8,idx==4)
        uv=[18+27*x for x in (a.flip,b.flip)]
        ax.plot(uv,[y,y],color="#879db2",lw=1.6,zorder=1)
        ax.scatter(uv[:1],[y],s=30,facecolor=BLUE,edgecolor="white",lw=.55,zorder=2)
        ax.scatter(uv[1:],[y],s=33,facecolor="white",marker="D",edgecolor=TEAL,lw=1.5,zorder=3)
        for dx,t,color in [(53.3,a.flip,BLUE),(66.5,b.flip,TEAL),(82.8,c.flip,TEAL)]:
            tt(ax,dx,y,f"{100*t:.1f}%",color,9.8,idx==4,"center")
        tt(ax,95.1,y,f"{c.variation:.3f}",INK,9.8,idx==4,"center")
    save(fig,out,"reassigned",preview)
    print("Wrote reassigned")

def later_windows(root,out,preview):
    d=read(root/"tables/window_effects.csv")
    def stat(model,mode):
        z=d.loc[(d.model==model)&(d["mode"]==mode)&(d.block=="multi")]
        assert len(z)==1 and int(z.iloc[0].n)==101
        return z.iloc[0]
    fig=plt.figure(figsize=(6.9,2.60))
    ax=axisoff(fig,(-.6,100),(-.14,7.65))
    tt(ax,0,7.15,"类别召回率",INK,10.8,True)
    for x,lab in [(23.3,"连续四窗模型"),(64.3,"重放问题模型")]:
        tt(ax,x,7.15,lab,INK,10.7,True)
    for x,cap,c in [(24,"仅首窗",BLUE),(48.5,"全部窗口",TEAL)]:
        ax.scatter([x],[.33],s=45,color=c,zorder=4)
        tt(ax,x+2.3,.33,cap,c,9.8)
    for j,(lab,n) in enumerate(zip(LABELS,[20,80,1])):
        y=5.36-1.6*j
        tt(ax,0,y,lab,INK,9.9)
        tt(ax,19.3,y,str(n)+" 条",MID,9.0,False,"right")
    for x,model,mode in [(23.3,"chunk","overlap"),(64.3,"repeat","question")]:
        first=stat(model,"first")
        allw=stat(model,mode)
        for p in (0,.5,1):
            dx=x+p*32.2
            ax.vlines(dx,1.28,5.97,lw=.65,color=RULE,ls=":")
            tt(ax,dx,6.34,f"{p:.0%}",MID,8.6,False,"center")
        for j in range(3):
            y=5.36-1.6*j
            bars=[(float(first[f"r_{j}"]),BLUE,.28),(float(allw[f"r_{j}"]),TEAL,-.28)]
            for p,c,dy in bars:
                dx=x+p*32.2
                ax.hlines(y+dy,x,dx,color=c,lw=3,alpha=.76)
                ax.scatter([dx],[y+dy],color=c,s=23,linewidths=.5,edgecolors="white",zorder=4)
                if p>.75:tt(ax,dx-1.6,y+dy,f"{p:.1%}","white",8.4,True,"right",
                           bbox=dict(boxstyle="round,pad=.08",facecolor=c,edgecolor=c))
                else:tt(ax,dx+1.6,y+dy,f"{p:.1%}",c,9,True)
    save(fig,out,"windows",preview)
    print("Wrote windows")

def fine_ties(root,out,preview):
    t=read(root/"tables/fine_tie_bounds.csv")
    fig=plt.figure(figsize=(7.04,2.96))
    ax=axisoff(fig,(-.046,.057),(-.62,5.42))
    mappings=[("双头 − 单细头","dual","fine"),("层级 − 单细头","hier","fine"),
              ("四窗 − 首窗","chunk","first"),("重放问题 − 四窗","repeat","chunk")]
    for ix,delta in enumerate([-.01,0,.01,.02,.03]):
        ax.vlines(delta,.05,4.52,color=MID if delta==0 else RULE,lw=.82 if delta==0 else .7,ls="-" if delta==0 else ":")
        value="0" if not delta else f"{delta:+.2f}".replace("-","−")
        tt(ax,delta,-.23,value,MID,9.3,delta==0,"center")
    ax.hlines(4.51,-.045,.056,color=RULE,lw=.85)
    tt(ax,-.045,4.98,"九类宏 F1 差值",INK,10.5,True)
    for x,cap,col in [(-.016,"任一票",BLUE),(.002,"同粗类",TEAL)]:
        ax.hlines(4.98,x-.0022,x+.0022,color=col,lw=2.3)
        tt(ax,x+.0037,4.98,cap,col,9.7)
    ax.scatter([.018],[4.98],s=28,marker="D",color=GOLD)
    tt(ax,.021,4.98,"首列",GOLD,9.7)
    for x,lab in [(.0377,"下界"),(.0508,"上界")]:
        tt(ax,x,4.98,lab,INK,10,True,"center")
    for i,(name,a,b) in enumerate(mappings):
        y=3.93-1.11*i
        tt(ax,-.045,y,name,INK,9.8,i==3)
        for rule,c,off in [("any",BLUE,.205),("same_parent",TEAL,-.205)]:
            q=t.loc[(t.rule==rule)&(t.a==a)&(t.b==b)].iloc[0]
            yl=y+off
            ax.hlines(yl,q.min_delta,q.max_delta,color=c,lw=2.05)
            ax.vlines([q.min_delta,q.max_delta],yl-.085,yl+.085,color=c,lw=1.22)
            if rule=="any":
                ax.scatter([q.default_first_column],[yl],marker="D",color=GOLD,edgecolors="white",linewidths=.55,s=35,zorder=5)
            for x,val in [(.0377,q.min_delta),(.0508,q.max_delta)]:
                tt(ax,x,yl,f"{val:+.4f}".replace("-","−"),c,9,False,"center")
        if i<3:ax.hlines(y-.55,-.045,.056,color=SOFT,lw=.7)
    save(fig,out,"ties",preview)
    print("Wrote ties")

def group_plot(root,out,preview):
    """Use each training item once per method. Overlapping topic flags are not totals."""
    d=read(root/"tables/oof_slices.csv")
    z=d[d.name=="first_direct"].set_index(["kind","block"])
    assert len(z)==11 and not z.index.duplicated().any()
    keys=[("speaker",str(j),k) for j,k in enumerate(("拜登","特朗普","奥巴马","小布什"))]
    keys.extend(("cue",j,k) for j,k in zip( ("economy","health","conflict","election"),
                                           ("经济","卫生","冲突","选举") ))
    fig=plt.figure(figsize=(7.0,3.90))
    ax=axisoff(fig,(-.5,100),(0,11.1))
    for x,title,align in [(0,"说话人","left"),(19,"题数","right"),(30,"不答数","right"),(47.6,"宏 F1","left"),
                          (77.7,"词袋","right"),(88.1,"首窗","right"),(99,"标准化","right")]:
        tt(ax,x,10.60,title,INK,10.4,True,align)
    lo=min(.3,np.floor(z[["macro_a","macro_b"]].min().min()*10)/10)
    hi=max(.8,np.ceil(z[["macro_a","macro_b"]].max().max()*10)/10)
    xmap=lambda v:35.0+32*(v-lo)/(hi-lo)
    for p in [lo,hi]:
        fx=xmap(p)
        ax.vlines(fx,1.35,10.05,lw=.72,ls=":",color=RULE)
        tt(ax,fx,10.60,f"{p:g}",MID,9.,False,"center")
    ax.vlines([xmap(p) for p in np.arange(lo+.1,hi-.025,.1)],1.35,10.05,lw=.5,ls=":",color=RULE,zorder=-1)
    ax.hlines([10.05,1.35],0,99.5,color=RULE,lw=.85)
    ax.axhspan(5.27,6.13,facecolor=BG,lw=0)
    tt(ax,0,5.70,"问题词项",INK,10.2,True)
    for j,(kind,key,label) in enumerate(keys):
        r=z.loc[(kind,key)]
        y=9.49-(j//4)*4.84-(j%4)*.96
        vals=[r.macro_b,r.macro_a,r.standardized_f1]
        assert all(0<=v<=1 for v in vals)
        tt(ax,0,y,label,INK,10.)
        tt(ax,19,y,f"{int(r.n):,}",MID,9.7,False,"right")
        tt(ax,30,y,str(int(r.n_2)),MID,9.7,False,"right")
        x,y2=xmap(vals[0]),xmap(vals[1])
        ax.plot([x,y2],[y,y],color="#8ba3b7",lw=1.35,zorder=2)
        ax.scatter([x],[y],s=29,marker="o",color="white",edgecolor=BLUE,lw=1.15,zorder=4)
        ax.scatter([y2],[y],s=32,marker="o",color=TEAL,edgecolor="white",lw=.55,zorder=5)
        for dx,v,c in zip([77.7,88.1,99],vals,[BLUE,TEAL,INK]):
            tt(ax,dx,y,f"{v:.3f}",c,9.65,c==TEAL,"right")
    for x,t,col,face in [(1.6,"问答词袋",BLUE,"white"),(21.4,"首窗双头",TEAL,TEAL)]:
        ax.scatter([x],[.64],s=29,color=face,edgecolor=col,lw=1.15)
        tt(ax,x+2.1,.64,t,col,9.6,False)
    tt(ax,99,.64,"末列将首窗结果换算到全体的类别比例",MID,9.15,False,"right")
    save(fig,out,"groups",preview)
    print("Wrote groups")

def refusal_length(root,out,preview):
    """Empirical refusal rates, keeping the same word bins in fitting and test."""
    df=read(root/"tables/length_bands.csv")
    d=df[df.task=="wgm"].set_index(["answer_words","split"])
    bands=("0-50","51-100","101-200","201-400","401+")
    assert sum(d.loc[(b,"fit"),"n"] for b in bands)==34147
    assert sum(d.loc[(b,"test"),"n"] for b in bands)==1720
    fig=plt.figure(figsize=(6.85,2.66))
    ax=axisoff(fig,(-.7,100.7),(-.1,7.1))
    tt(ax,0,6.62,"回复词数",INK,10.4,True)
    for x,lab,c in [(68,"拟合",BLUE),(80.7,"测试",TEAL),(100,"测试拒答数",INK)]:
        tt(ax,x,6.62,lab,c,10.1,True,"right")
    for p in [0,.25,.50,.75,1.]:
        dx=18+37.0*p
        ax.vlines(dx,1.04,6.10,lw=.6,color=RULE,ls=":",zorder=1)
        tt(ax,dx,6.6,f"{p:.0%}",MID,9,False,"center")
    ax.hlines([1.04,6.10],0,100,lw=.78,color=RULE)
    for j,k in enumerate(bands):
        y=5.55-j
        tt(ax,0,y,k.replace("-","–"),INK,10.2)
        for split,c,px,offset in (("fit",BLUE,68,.16),("test",TEAL,80.7,-.16)):
            r=d.loc[(k,split)]
            assert r.n_0+r.n_1==r.n
            q=r.n_1/r.n
            ax.hlines(y+offset,18,18+37*q,color=c,lw=3.55,alpha=.89)
            tt(ax,px,y,f"{q:.1%}",c,10.,False,"right")
        tt(ax,100,y,f"{int(r.n_1)} / {int(r.n)}",INK,10.,False,"right")
    for x,l,c in ((0,"拟合数据",BLUE),(24.8,"测试数据",TEAL)):
        ax.hlines(.40,x,x+4.4,color=c,lw=3.85)
        tt(ax,x+6,.4,l,c,9.5)
    tt(ax,100,.4,"各长度区间内拒答所占的比例",MID,9.3,False,"right")
    save(fig,out,"refusal_length",preview)
    print("Wrote refusal_length")

def _points(x,d=2):
    # All x values are on [−1,1]. Label differences on a 100-point scale.
    q=float(x)*100
    if round(q,d)==0:return f"{abs(q):.{d}f}"
    return f"{q:+.{d}f}".replace("-","−")

def _radius(values):
    z=np.abs(np.asarray(values,dtype=float)).max()
    for v in [.002,.005,.01,.015,.02,.03,.04,.05,.06,.08,.1,.12,.15,.2,.25,.3,.35,.4,.5,.6,.8,1.0]:
        if z<v*.965:return v
    return 1.01

def budget_plot(root,out,preview):
    """Two changes at each label budget. Compare only within the same model family."""
    d=read(root/"tables/wgm_comparisons.csv").set_index(["a","b","block"])
    names=[("10%  访谈减通用","w10_warm","w10_base"),
           ("30%  访谈减通用","w30_warm","w30_base"),
           ("全量  访谈减通用","w100_warm","w100_base"),
           ("10%  回复减问答","w10_answer","w10_qa"),
           ("30%  回复减问答","w30_answer","w30_qa"),
           ("全量  回复减问答","w100_answer","w100_qa")]
    rows=[(name,d.loc[(a,b,"all")]) for name,a,b in names]
    assert all(row.n==1720 and row.groups==row.n for _,row in rows)
    radius=_radius([row[k] for _,row in rows for k in ("macro_lo","macro_hi","macro_delta")])
    fig=plt.figure(figsize=(6.86,2.74))
    ax=axisoff(fig,(-.65,100.65),(-.05,7.31))
    tt(ax,0,6.85,"训练条件",INK,10,True)
    tt(ax,77.2,6.85,"差值",INK,9.7,True,"right")
    tt(ax,100,6.85,"95% 区间",INK,9.7,True,"right")
    pos=lambda v:46.1+18.8*v/radius
    ax.hlines([.14,6.39],0,100,lw=.8,color=RULE)
    for t in [-1,-.5,0,.5,1]:
        x=pos(t*radius)
        ax.vlines(x,.14,6.39,lw=.9 if t==0 else .55,ls="-" if t==0 else ":",color=MID if t==0 else RULE)
        txt=_points(t*radius,2).rstrip("0").rstrip(".") if t else "0"
        tt(ax,x,6.85,txt,MID,9,False,"center")
    for level in [3.24]:
        ax.hlines(level,0,100,color=RULE,lw=.52)
    for i,(title,z) in enumerate(rows):
        y=5.85-i*1.04
        c=BLUE if i<3 else TEAL
        tt(ax,0,y,title,INK,9.7)
        low,high=pos(z.macro_lo),pos(z.macro_hi)
        ax.hlines(y,low,high,color=c,lw=1.45)
        ax.vlines([low,high],y-.113,y+.113,color=c,lw=.8)
        ax.scatter([pos(z.macro_delta)],[y],s=29,zorder=4,color=c,edgecolor="white",linewidth=.58)
        tt(ax,77.2,y,_points(z.macro_delta),c,10,True,"right")
        tt(ax,100,y,_points(z.macro_lo)+" 至 "+_points(z.macro_hi),MID,9.1,False,"right")
    save(fig,out,"budget_effect",preview)

def _matched_plot(root,out,preview,source,panels,name):
    """Pair identical draws, and display each draw rather than a test confidence interval."""
    table=root/"tables"
    if source=="space":
        frame=read(table/"space_draws.csv").rename(columns={"variant":"model"})
        comp=read(table/"space_comparisons.csv")
    else:
        frame=read(table/"frozen_draws.csv")
        comp=read(table/"frozen_comparisons.csv")
    rows={}
    vals=frame.pivot(index=["prompts","draw"],columns="model",values="macro_f1")
    budgets=[8,32,128,512]
    for i,(_,a,b) in enumerate(panels):
        for j,q in enumerate(budgets):
            v=(vals[a]-vals[b]).loc[q].sort_index().to_numpy()
            assert len(v)==12 and np.isfinite(v).all()
            truth=comp.loc[(comp.a==a)&(comp.b==b)&(comp.prompts==q)]
            assert len(truth)==1
            z=truth.iloc[0]
            diff=z.macro_delta if source=="space" else z.delta
            win=int(z.wins if source=="space" else z.win)
            assert abs(v.mean()-diff)<1e-10
            rows[i,j]=(v,diff,win)
    fig=plt.figure(figsize=(6.86,2.76))
    ax=axisoff(fig,(-.7,100.7),(-.2,6.15))
    tt(ax,0,5.62,"请求数",INK,9.7,True)
    ax.hlines([1.12,5.12],0,100,lw=.76,color=RULE)
    for j,n in enumerate(budgets):
        y=4.60-j
        tt(ax,0,y,str(n),INK,10.1,True)
        if j<3:ax.hlines(y-.5,0,100,lw=.4,color=RULE)
    for i,(title,a,b) in enumerate(panels):
        # Symmetric axes per panel. Each panel can span a different numerical range.
        radius=_radius([v for k,(v,_,_) in rows.items() if k[0]==i])
        left=9.3+i*46
        center=left+12.8
        c=BLUE if i==0 else TEAL
        tt(ax,center,5.62,title,c,10.1,True,"center")
        tt(ax,left+34.7,5.62,"均差",INK,9.5,True,"right")
        tt(ax,left+44.2,5.62,"胜次",INK,9.5,True,"right")
        scale=lambda x:center+x*12.5/radius
        for t in [-1,0,1]:
            x=scale(t*radius)
            label=_points(t*radius,2).rstrip("0").rstrip(".") if t else "0"
            ax.vlines(x,1.12,5.12,color=MID if t==0 else RULE,lw=.86 if t==0 else .54,ls="-" if t==0 else ":")
            tt(ax,x,.69,label,MID,9,False,"center")
        for j,n in enumerate(budgets):
            y=4.60-j
            v,m,w=rows[i,j]
            # Each dot keeps the same height for the same draw across rows and panels.
            ax.scatter(scale(v),y+np.linspace(-.318,.318,len(v)),s=9,facecolor=c,alpha=.49,edgecolor="none",zorder=3)
            ax.scatter(scale(m),y,s=28,marker="D",color=c,edgecolor="white",linewidth=.65,zorder=5)
            tt(ax,left+34.7,y,_points(m,1),c,10,True,"right")
            tt(ax,left+44.2,y,str(w),INK,10,False,"right")
    save(fig,out,name,preview)

def frozen_plot(root,out,preview):
    _matched_plot(root,out,preview,"frozen",
        [("访谈减通用","qe_cls","base_cls"),("访谈减回复词袋","qe_cls","answer")],"frozen_pair")

def space_plot(root,out,preview):
    _matched_plot(root,out,preview,"space",
        [("正交余量减两维","residual","span"),("完整减正交余量","full","residual")],"space_pair")

def region_plot(root,out,preview):
    from matplotlib.patches import Rectangle
    z=read(root/"tables/position.csv")
    names=["开头","中间","结尾","全文"]
    keys=["begin","center","end","full"]
    fig=plt.figure(figsize=(7.1,2.47))
    ax=axisoff(fig,(0,101),(0,7.20))
    for origin,t,label,c in [(0,"qe","访谈清晰度",BLUE),(52,"wgm","对话拒答",TEAL)]:
        sub=z.loc[z.task==t]
        values=sub.pivot(index="trained",columns="visible",values="macro_f1").loc[keys,keys].values
        assert values.shape==(4,4) and np.isfinite(values).all()
        norm=(values-values.min())/(values.max()-values.min()+1e-9)
        col=LinearSegmentedColormap.from_list("within",["#f2f6fa",c])
        tt(ax,origin+.7,6.65,label,c,11.2,True)
        tt(ax,origin+48.2,6.65,f"测试 {sub.test.iloc[0]:,} 条",MID,10.3,False,"right")
        tt(ax,origin+4.65,5.53,"训练↓",MID,9.6,False,"center")
        for j,name in enumerate(names):
            tt(ax,origin+14+9.76*j,5.53,name,MID,10,True,"center")
            tt(ax,origin+4.35,4.34-j*1.20,name,MID,10,False,"center")
        for i in range(4):
            for j in range(4):
                x,y=origin+14+j*9.76,4.34-i*1.20
                s=norm[i,j]**1.35
                ax.add_patch(Rectangle((x-4.69,y-.558),9.38,1.116,fc=col(s),ec="none"))
                rgb=np.array(col(s)[:3])
                lum=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4) @ np.array([.2126,.7152,.0722])
                fg="white" if lum<.18 else "#081527"
                tt(ax,x,y,f"{values[i,j]:.3f}",fg,10.55,i==j,"center")
        ax.hlines(6.04,origin+.7,origin+48.2,color=RULE,lw=.68)
    save(fig,out,"reply_region",preview)


def scale_plot(root,out,preview):
    """Display only the matched seeds, using the same scale across both subsets."""
    panel=read(root/"tables/matched_scale.csv").set_index(["a","b","block"])
    assert len(panel)==4
    fig=plt.figure(figsize=(6.94,2.48))
    ax=axisoff(fig,(-.5,100.5),(-.47,5.45))
    for x,cap in [(0,"设置变化"),(25,"测试范围")]:
        tt(ax,x,4.97,cap,INK,10.3,True)
    tt(ax,61.5,4.97,"宏 F1 差值 × 100",INK,10.3,True,"center")
    tt(ax,99.85,4.97,"差值",INK,10.3,True,"right")
    def pos(x):
        return 54.5+2.86*x
    ax.hlines([.55,2.57,4.54],0,100,color=RULE,lw=.83)
    for v in [-5,0,5,10]:
        x=pos(v)
        ax.vlines(x,.56,4.54,color=MID if not v else RULE,lw=1 if not v else .7,zorder=0)
        tt(ax,x,.10,("−5" if v<0 else str(v)),MID,9.5,False,"center")
    for i,(title,u,v) in enumerate([("Large 减 Base","large","base"),("MNLI 减 Large","mnli","large")]):
        tt(ax,0,3.58-i*2.01,title,INK,10.0,True)
        for j,(key,label,color) in enumerate([("all","全部 308 题",BLUE),("unseen_url","新来源 190 题",TEAL)]):
            r=panel.loc[(f"scale_{u}_single_direct",f"scale_{v}_single_direct",key)]
            assert r.seeds=="13+42" and r.draws==10000 and r.groups==(17 if j else 56)
            y=4.03-i*2.01-j*.90
            tt(ax,25,y,label,MID,9.4)
            low,mid,high=[float(r["macro_"+k])*100 for k in ["lo","delta","hi"]]
            assert -5.2<=low<=mid<=high<=10.3
            ax.hlines(y,pos(low),pos(high),color=color,lw=1.73)
            ax.vlines([pos(low),pos(high)],y-.10,y+.10,color=color,lw=.95)
            ax.scatter(pos(mid),y,s=48,c=color,edgecolor="white",linewidth=.7,zorder=3)
            tt(ax,99.85,y,f"{mid:+.2f}".replace("-","−"),color,10.2,True,"right")
    save(fig,out,"scale_effect",preview)
    print("Wrote scale_effect")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("part",nargs="?",default="data")
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--out",type=Path)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    setup()
    routes={"data":data_plots,"scale":scale_plot,"position":region_plot,"space":space_plot,"frozen":frozen_plot,"budget":budget_plot,"refusal-length":refusal_length,"groups":group_plot,"ties":fine_ties,"window":later_windows,"question":question_plot,"input":input_plots,"main":main_plots}
    for key,f in routes.items():
        if a.part in ("all",key):f(a.root,a.out or a.root/"plots",a.preview)
    assert a.part=="all" or a.part in routes

if __name__=="__main__":main()
