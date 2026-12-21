import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
p=pd.read_csv('states.csv').query('k==3')
s=pd.read_csv('scores_daily.csv').rename(columns={'time':'date'})
t=p.merge(s,on=['date','site'],validate='one_to_one')
t['bin']=pd.cut(t.p,[0,.25,.5,.75,1])
t['win']=t.h0<t.relative
z=t.groupby('bin',observed=True).agg({'p':['mean','size'],'changed':'mean','win':'mean','relative':'mean','relative3':'mean','h0':'mean'})
print(z.round(4))
z.to_csv('calibration.csv')
fig,axs=plt.subplots(1,2,figsize=(14,7.875))
fig.subplots_adjust(left=.08,bottom=.21,top=.70,right=.96,wspace=.31)
navy='#183351';teal='#008172';red='#c05b26'
fig.text(.06,.89,'状态转移概率能否指导历史信息的使用？',fontsize=25,weight='bold',color=navy)
fig.text(.06,.805,'三状态代理模型   /   11 轮时间验证   /   774 个场站日',color=teal,fontsize=16)
a,b=axs
a.set_title('按模型给出的转移概率分组',pad=20)
for col,label,color in [('changed','观测代理状态改变',teal),('win','无历史模型误差更低',red)]:
    y=z[col,'mean'].values*100
    a.plot(range(4),y,marker='o',lw=3,label=label,color=color)
    for i,q in enumerate(y):a.text(i,q+(5 if (col=='win' and i<2 or col=='changed' and i>=2) else -7),f'{q:.0f}%',ha='center',color=color)
a.set_xticks(range(4),['0–25%','25–50%','50–75%','75–100%']);a.set_ylim(0,100);a.set_ylabel('组内占比（%）');a.legend(frameon=False,loc='upper left',fontsize=11)
b.set_title('门控对功率误差的影响（nMAE，%）',pad=20)
d=pd.read_csv('comparison.csv',index_col=0)
for j,(key,label,color) in enumerate([('relative','相对残差单模型',navy),('relative3','三状态门控',teal)]):
    vals=d.loc[key,['stable','jump','mean']]
    pos=np.arange(3)+.18*(2*j-1)
    b.bar(pos,vals,width=.34,color=color,label=label)
    for xi,q in zip(pos,vals):b.text(xi,q+.045,f'{q:.3f}',ha='center',fontsize=12)
b.set_xticks(range(3),['变化较小','变化较大','全部']);b.set_ylim(0,4);b.legend(frameon=False,ncol=2,fontsize=11)
for ax in axs:ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
fig.text(.06,.074,'左图按预测前的转移概率分组。右图沿用 C6 事后天气分组。代理状态由辐照度划分，真实隐状态未知。',color=navy)
fig.savefig('gate.png',dpi=160)
fig.savefig('gate.svg')

