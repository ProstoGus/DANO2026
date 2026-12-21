"""Reproduce the client-year main model and profession robustness check."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices

def prepare(path):
    d = pd.read_csv(path, low_memory=False)
    if len(d.columns) == 1: d = pd.read_csv(path, sep=';', low_memory=False)
    d['open'] = pd.to_datetime(d.open_dt, errors='coerce')
    info = pd.to_datetime(d.info_dt, errors='coerce')
    keys = ['client_id', 'year']
    cols = ['gender_cd','education_level','marital_status','children_cnt','age_group',
            'settlement_type','avg_monthly_spend_scaled','job_category']
    dem = d.sort_values('info_dt').groupby(keys)[cols].last().reset_index()
    same_open = d.open.dt.year.eq(d.year) & d['open'].le(info)
    target = d.assign(y=(same_open & d.credit_type_desc.eq('Микрозаем')).astype(int)).groupby(keys).y.max().reset_index()
    a = dem.merge(target, on=keys, validate='one_to_one').dropna(subset=['avg_monthly_spend_scaled','gender_cd']).copy()
    a['married'] = a.marital_status.isin(['В браке','Гражданский брак']).astype(int)
    a['has_child'] = pd.to_numeric(a.children_cnt, errors='coerce').gt(0).astype(int)
    a['nonurban'] = ~a.settlement_type.astype(str).str.strip().str.lower().eq('город')
    a['nonurban'] = a['nonurban'].astype(int)
    a['age_group'] = a.age_group.replace({'70-79':'70-89','80-89':'70-89'})
    a = a.loc[a.age_group.isin(['20-29','30-39','40-49','50-59','60-69','70-89'])].copy()
    a['education_level'] = a.education_level.replace({'Учёная степень':'Академическая и учёная степень','Академическая степень':'Академическая и учёная степень'})
    lspend = np.log2(1 + a.avg_monthly_spend_scaled)
    a['spend_z'] = (lspend-lspend.mean()) / lspend.std(ddof=0)
    a['edu4'] = pd.Categorical(a.education_level, categories=['Среднее','Неоконченное высшее','Высшее','Академическая и учёная степень'], ordered=True)
    a['job2'] = a.job_category.fillna('Неизвестно')
    return a.dropna(subset=['edu4','spend_z','age_group']).reset_index(drop=True)

def fit(a, formula, path):
    model = smf.glm(formula, a, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups':a.client_id})
    _, x = dmatrices(formula, a, return_type='dataframe')
    v = pd.Series(np.diag(np.linalg.inv(x.drop(columns='Intercept').corr())), index=x.columns[1:])
    ci = model.conf_int()
    out = pd.DataFrame({'beta':model.params,'p_value':model.pvalues,'odds_ratio':np.exp(model.params),'CI_lower':np.exp(ci[0]),'CI_upper':np.exp(ci[1]),'VIF':v})
    out.to_csv(path, encoding='utf-8-sig')
    r = np.zeros(len(model.params))
    r[model.params.index.get_loc('C(edu4)[T.Неоконченное высшее]')] = 1
    r[model.params.index.get_loc('C(edu4)[T.Высшее]')] = -1
    test = model.t_test(r)
    print(path, 'N=', model.nobs,'pseudo_R2=',1-model.llf/model.llnull,'pairwise_delta=',float(test.effect[0]),'p=',float(test.pvalue))
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', help='Authorized cleaned input: dano2026_clean_updated.csv')
    parser.add_argument('--out', default='results/recomputed')
    args=parser.parse_args()
    output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    a=prepare(args.csv)
    print('Client-year observations',len(a),'clients',a.client_id.nunique(),'positive',a.y.sum())
    f='y ~ C(edu4) + spend_z + C(age_group, Treatment(reference="30-39")) + married + has_child + nonurban'
    fit(a,f,output/'main_model.csv')
    fit(a,f+' + C(job2)',output/'occupation_model.csv')
