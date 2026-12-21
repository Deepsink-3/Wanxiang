from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':14,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path'})
navy='#142F49'; teal='#008477'; orange='#CE521F'; gray='#5C7083'; blue='#3364C1'
mpl.rcParams.update({'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':navy})
tab=pd.read_csv('summary.csv',index_col=0)
daily=pd.read_csv('daily.csv')
out=Path('figures');out.mkdir(exist_ok=True)
pdf=PdfPages('C6_figures.pdf')
def page(i,title,sub):
    f=plt.figure(figsize=(13.6,7.65))
    f.text(.055,.915,f'C6   /   0{i}     光伏功率预测     •     2025',color=teal,size=13,weight='bold')
    f.text(.055,.818,title,weight='bold',size=26)
    f.text(.055,.755,sub,color=gray,size=14)
    return f
def save(f,i,note):
    f.text(.055,.046,note,color=gray,size=12)
    for a in f.axes:
        a.tick_params(length=0,pad=8)
        a.set_axisbelow(True)
    f.savefig(out/f'{i}.png',dpi=180)
    f.savefig(out/f'{i}.svg')
    pdf.savefig(f);plt.close(f)
f=page(1,'移除特征后，全天预测误差如何变化？','横轴为消融版减完整模型的 nMAE（百分点）。右侧表示移除后误差上升，线段为配对 95% 区间。')
a=f.add_axes([.23,.18,.60,.50])
names={'h0':'全部历史信息','irr':'历史辐照度','power':'历史功率','temp':'温度信息','sun':'日照包络与归一化','shape':'预报曲线统计'}
d=tab.loc[list(names)].sort_values('delta')
for i,(k,v) in enumerate(d.iterrows()):
    c=teal if v.lo7>0 else orange if v.hi7<0 else gray
    a.plot([v.lo7,v.hi7],[i,i],lw=3,color=c)
    a.scatter(v.delta,i,s=100,color=c,zorder=4)
    a.text(1.05,i,f'{v.delta:+.4f}',transform=a.get_yaxis_transform(),va='center',color=c,weight='bold')
a.set_yticks(range(len(d)),[names[k] for k in d.index]);a.axvline(0,color=navy,lw=1);a.grid(axis='x',alpha=.2)
save(f,1,'按月进行 7 日循环分块抽样，三站同步，共 5,000 次。区间跨零时，贡献方向仍不确定。')
f=page(2,'历史窗口与天气变化','各窗口使用相同的训练日期与评估样本。场景按相邻两天实测日均辐照度的变化幅度事后划分。')
d=tab.loc[['h0','h1','h3','h5','full']]
for j,(k,name,c) in enumerate([('all','全部场站日',navy),('stable','天气变化较小',teal),('jump','天气变化较大',orange)]):
    a=f.add_axes([.085+j*.31,.21,.235,.43]);a.set_title(name,color=c,pad=15)
    a.plot(range(5),d[k],color=c,lw=3,marker='o',ms=9)
    a.margins(y=.35,x=.12)
    for i,v in enumerate(d[k]):a.annotate(f'{v:.3f}',(i,v),(0,12),textcoords='offset points',ha='center',fontsize=11)
    a.set_xticks(range(5),['0天','1天','3天','5天','7天']);a.grid(axis='y',alpha=.2);a.tick_params(axis='y',labelsize=10)
save(f,2,'纵轴为 nMAE（%），越低越好。各图纵轴范围不同。0 天保留次日预报和既有训练数据。')
f=page(3,'双模型融合能否降低误差？','每格为三站平均 nMAE（%）。同列最低值用绿色标出，冬季仅包括 2 月和 12 月。')
keys=['ridge','physical','old','relative','fixed','no_ridge','full']
labels=['官方岭回归','仅功率转换','日照包络残差','相对残差','两模型等权','弱光调整后','再加入岭回归（完整）']
cols=['all','winter','weak','winter_weak','official']
for j,t in enumerate(['全部','冬季','弱光','冬季弱光','官方日期']):f.text(.39+.128*j,.665,t,ha='center',color=gray)
for i,k in enumerate(keys):
    y=.60-.073*i
    f.text(.065,y,labels[i],weight='bold' if k=='full' else 'normal')
    for j,c in enumerate(cols):
        b=tab.loc[k,c]==tab.loc[keys,c].min()
        f.text(.39+.128*j,y,f'{tab.loc[k,c]:.4f}',ha='center',color=teal if b else navy,weight='bold' if b else 'normal')
save(f,3,'弱光仅统计预报辐照度大于 0 且不超过 200 W/m² 的点。官方日期为 12 月 7、15、23、31 日。')
f=page(4,'同样的校正方法，何时奏效、何时失准？','上图比较辐照度，单位 W/m²。下图比较发电功率占装机容量的百分比。')
for j,k in enumerate(['success','failure']):
    v=pd.read_csv(k+'.csv')
    s=v.site.iloc[0];date=v.time.iloc[0][:10]
    row=daily[(daily.date==date)&(daily.site==s)].iloc[0]
    x=np.arange(96)/4
    for q in range(2):
        a=f.add_axes([.09+j*.48,.455-q*.30,.38,.18])
        if not q:
            a.set_title(('改善最大' if not j else '完整模型误差最大')+f'   /   {s} 站   {date}',fontsize=15,pad=19)
            a.plot(x,v.obs,color=navy,lw=2,label='实测');a.plot(x,v.nwp,color=orange,lw=2,ls='--',label='预报')
        else:
            for z,c,l in [('actual',navy,'实测'),('ridge',orange,'岭回归'),('full',teal,'完整模型')]:a.plot(x,100*v[z],color=c,lw=2,label=l,ls='--' if z=='ridge' else '-')
            a.set_title(f'全天 nMAE    {row.ridge:.2f}%  →  {row.full:.2f}%',size=13,pad=7)
        a.set_xlim(0,24);a.set_xticks(range(0,25,4));a.grid(axis='y',alpha=.2);a.tick_params(labelsize=11)
        a.legend(loc='upper left',fontsize=10,frameon=False,handlelength=1.2)
save(f,4,'按全部 774 个场站日选取两个极端案例，仅用于解释误差。实测辐照度未传入预测程序。')


f=page(5,'B 站过度校正案例：加入历史信息后高估了功率','2025 年 5 月 9 日   /   相对官方岭回归退步最大的一天   /   纵轴为功率占装机容量的百分比')
v=pd.read_csv('regression.csv')
a=f.add_axes([.09,.20,.54,.46])
for key,name,c,ls in [('actual','实测',navy,'-'),('full','完整模型',orange,'-'),('ridge','岭回归',blue,'--'),('h0','移除历史',teal,':')]:
    a.plot(x,100*v[key],lw=2.6,label=name,color=c,ls=ls)
a.set_xticks(range(0,25,4));a.set_xlim(0,24);a.grid(axis='y',alpha=.2);a.legend(ncol=2,frameon=False,fontsize=12)
f.text(.7,.63,'全天 nMAE',color=gray)
for i,(key,label,c) in enumerate([('ridge','岭回归',blue),('h0','移除历史',teal),('full','完整模型',orange)]):
    f.text(.7,.51-i*.115,label,color=c)
    f.text(.94,.51-i*.115,f'{100*abs(v[key]-v.actual).mean():.3f}%',ha='right',size=19,weight='bold',color=c)
save(f,5,'该日气象预报的辐照度 MAE 仅 25.86 W/m²。移除历史并重新训练后，功率误差接近岭回归。')
pdf.close()

