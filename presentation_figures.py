"""Reconstructed plotting code for the education/MFO presentation.
Use the same cleaned dataset version as the slides for exact numerical replication.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from matplotlib.colors import LinearSegmentedColormap
from final_model import prepare, fit

GREEN, RED = '#20C69A', '#F91753'
EDU = ['Среднее','Неоконченное высшее','Высшее','Академическая и учёная степень']
LABELS = ['Среднее','Неоконченное\nвысшее','Высшее','Академическая\nи учёная степень']
FORMULA = 'y ~ C(edu4) + spend_z + C(age_group, Treatment(reference="30-39")) + married + has_child + nonurban'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':12,'figure.facecolor':'white'})

def read(path):
    d = pd.read_csv(path, low_memory=False)
    return pd.read_csv(path,sep=';',low_memory=False) if len(d.columns)==1 else d

def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/name,dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def credit_penetration(d,out):
    d=d.copy()
    d['education_level']=d.education_level.replace({'Учёная степень':EDU[-1],'Академическая степень':EDU[-1]})
    clients=d.sort_values(['year','info_dt']).drop_duplicates('client_id',keep='last').set_index('client_id')
    clients=clients[clients.education_level.isin(EDU)]
    flags=pd.crosstab(d.client_id,d.credit_type_desc).gt(0).reindex(clients.index,fill_value=False)
    groups=clients.education_level
    count=groups.value_counts().reindex(EDU)
    rates=flags.groupby(groups).mean().reindex(EDU)
    rates.to_csv(out/'credit_penetration.csv')
    def bar(ax,col):
        p=rates[col]*100
        ax.bar(range(4),p,color=GREEN,width=.64)
        ax.axhline(flags[col].mean()*100,color=RED,ls='--',label='Вся выборка')
        ax.set_xticks(range(4),[f'{l}\n(n={n:,})' for l,n in zip(LABELS,count)])
        ax.set_ylabel('Доля клиентов, %')
        ax.set_title(col,fontweight='bold')
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
        for i,v in enumerate(p):
            ax.text(i,v+.5,f'{v:.2f}%',ha='center',fontweight='bold')
        ax.legend(frameon=False)
    fig,ax=plt.subplots(figsize=(12,6));bar(ax,'Микрозаем');save(fig,out,'education_microloans.png')
    cols=['Ипотека','Автокредит','Кредитная карта','Потребительский кредит','Дебетовая карта с овердрафтом','Нецелевой кредит наличными']
    fig,axs=plt.subplots(2,3,figsize=(19,10))
    for ax,col in zip(axs.ravel(),cols):
        if col in rates: bar(ax,col)
        else: ax.set_axis_off()
    save(fig,out,'education_other_credit_types.png')
    print('Clients:',len(clients),'microloan holders:',flags['Микрозаем'].sum())
    # Factual customer profile: compare within-category penetration as well as counts.
    profile=[]
    for feature in ['education_level','gender_cd','age_group','marital_status','children_cnt','settlement_type','job_category']:
        if feature not in clients: continue
        t=pd.DataFrame({'group':clients[feature],'mfo':flags['Микрозаем'].astype(int)})
        stats=t.groupby('group',dropna=False).mfo.agg(['size','sum','mean']).reset_index()
        stats.insert(0,'feature',feature)
        profile.append(stats)
    pd.concat(profile,ignore_index=True).to_csv(out/'demographic_profile.csv',index=False)
    t = pd.concat(profile,ignore_index=True)
    t = t[t.feature.eq('education_level')].set_index('group').reindex(EDU)
    fig,ax=plt.subplots(figsize=(11,6))
    ax.bar(range(4),100*t['mean'],color=GREEN)
    ax.set_xticks(range(4),LABELS);ax.set_ylabel('Доля клиентов с микрозаймом, %')
    save(fig,out,'demographic_education_normalized.png')

def model_figures(a,model,out):
    X=pd.DataFrame(model.model.exog,columns=model.model.exog_names,index=a.index)
    X=X.drop(columns='Intercept')
    X['Микрозайм']=a.y
    c=X.corr();mask=np.triu(np.ones(c.shape,dtype=bool),k=1)
    fig,ax=plt.subplots(figsize=(14,12))
    sns.heatmap(c,mask=mask,vmin=-1,vmax=1,center=0,cmap=LinearSegmentedColormap.from_list('custom',[GREEN,'white',RED]),annot=True,fmt='.2f',square=True,ax=ax)
    save(fig,out,'model_correlations.png')
    b=model.params.drop('Intercept');ci=model.conf_int().loc[b.index]
    fig,ax=plt.subplots(figsize=(10,8))
    ax.errorbar(b,np.arange(len(b)),xerr=[b-ci[0],ci[1]-b],fmt='o',color=GREEN,ecolor=GREEN,capsize=4)
    ax.axvline(0,color=RED,ls='--');ax.set_yticks(range(len(b)),b.index);ax.invert_yaxis();ax.set_xlabel('Коэффициент β и 95% ДИ')
    save(fig,out,'model_confidence_intervals.png')
    tab=pd.read_csv(out/'main_model.csv',index_col=0)
    names=['C(edu4)[T.Высшее]','C(edu4)[T.Неоконченное высшее]','C(edu4)[T.Академическая и учёная степень]','spend_z']
    rows=[]
    for name in ['Intercept']+names:
        row=tab.loc[name]
        rows.append([name.replace('C(edu4)[T.','').rstrip(']').replace('Intercept','Свободный член').replace('spend_z','Расходы (Z-score)'),f'{row.beta:.2f}',f'{row.p_value:.2g}',f'{row.VIF:.1f}' if pd.notna(row.VIF) else '—'])
    fig,ax=plt.subplots(figsize=(12,3));ax.axis('off')
    t=ax.table(cellText=rows,colLabels=['Признак','Вес β','p-value','VIF'],cellLoc='center',loc='center',colWidths=[.55,.15,.15,.15])
    t.auto_set_font_size(False);t.set_fontsize(14);t.scale(1,2)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('white');cell.set_facecolor(GREEN if r==0 else '#e4f6f1')
        if r==0:cell.set_text_props(color='white',weight='bold')
    save(fig,out,'model_table.png')
    print('Odds change, percent:',((np.exp(model.params[names])-1)*100).to_dict())

def boxplots(credits,demo,out):
    credits=credits.copy();demo=demo.copy()
    vals=[credits[c] for c in ['credit_amount_scaled','outstanding_amt_scaled','interest_rate']]
    vals += [credits.groupby('client_id').credit_id.nunique(),demo.avg_monthly_spend_scaled]
    labels=['Сумма кредита','Остаток долга','Процентная ставка','Количество кредитов','Расходы']
    fig,axs=plt.subplots(1,len(vals),figsize=(18,6))
    for ax,value,label in zip(axs,vals,labels):
        x=pd.to_numeric(value,errors='coerce').dropna()
        ax.boxplot(x,patch_artist=True,boxprops={'facecolor':GREEN},medianprops={'color':'black'},flierprops={'marker':'.','markersize':2,'markeredgecolor':RED,'alpha':.4})
        ax.set_yscale('symlog',linthresh=1);ax.set_title(label);ax.set_xticks([])
    save(fig,out,'raw_boxplots.png')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cleaned');parser.add_argument('--credits');parser.add_argument('--demography');parser.add_argument('--out',default='generated')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    d=read(args.cleaned);credit_penetration(d,out)
    a=prepare(args.cleaned)
    model=fit(a,FORMULA,out/'main_model.csv');model_figures(a,model,out)
    for year,g in a.groupby('year'):
        try: fit(g.reset_index(drop=True),FORMULA,out/f'model_{year}.csv')
        except (ValueError,np.linalg.LinAlgError) as e: print(year,e)
    if args.credits and args.demography:boxplots(read(args.credits),read(args.demography),out)
if __name__=='__main__':main()
