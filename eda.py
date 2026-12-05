import pandas as pd, numpy as np, sys
from sklearn.metrics import roc_auc_score
D=sys.argv[1]
tr=pd.read_csv(D+'/train.csv',parse_dates=['event_time_utc']); te=pd.read_csv(D+'/test.csv',parse_dates=['event_time_utc'])
u=pd.read_csv(D+'/users.csv'); d=pd.read_csv(D+'/devices.csv')
print(tr.event_time_utc.min(),tr.event_time_utc.max(),te.event_time_utc.min(),te.event_time_utc.max())
print('fraud by day'); print(tr.groupby(tr.event_time_utc.dt.date).is_fraud.agg(['mean','sum','size']).to_string())
t=tr.merge(u,on='user_id',how='left').merge(d,on='device_id',how='left')
for c in ['tx_region','channel','kyc_tier','home_region','os_family','is_emulator_flag']:
    print(t.groupby(c).is_fraud.agg(['mean','sum','size']).to_string())
t['mm']=(t.tx_region!=t.home_region).astype(int); print('mismatch',t.groupby('mm').is_fraud.agg(['mean','sum','size']))
t['ratio']=t.amount_inr/t.typical_spend_inr
for c in ['amount_inr','ip_risk_score','account_age_days','typical_spend_inr','device_age_days','ratio']:
    print(c, roc_auc_score(t.is_fraud,t[c]))
print('hour'); print(t.groupby(t.event_time_utc.dt.hour).is_fraud.mean().round(4).to_dict())
print('users in users.csv?', tr.user_id.isin(u.user_id).mean(), te.user_id.isin(u.user_id).mean(), 'dev', tr.device_id.isin(d.device_id).mean(), te.device_id.isin(d.device_id).mean())
print('test dist'); 
for c in ['tx_region','channel']: print(pd.concat([tr[c].value_counts(normalize=True),te[c].value_counts(normalize=True)],axis=1).round(3))
print(tr[['amount_inr','ip_risk_score']].describe().T, te[['amount_inr','ip_risk_score']].describe().T)
# per-user fraud concentration
g=tr.groupby('user_id').is_fraud.sum(); print('users with fraud',(g>0).sum(), g.value_counts().head())
gd=tr.groupby('device_id').is_fraud.sum(); print('devices w fraud',(gd>0).sum(), gd.value_counts().head())
f=t[t.is_fraud==1]; print(f.head(20).to_string())
