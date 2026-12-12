"""Validation-only configuration selection for experiment A. No drift tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

RAW = ['template_surprise_raw','semantic_surprise_raw','time_surprise_raw']
WEIGHTS = {'v2':(.8,.15,.05),'template':(1,0,0),'semantic':(0,1,0),'time':(0,0,1),
           'balanced':(1/3,1/3,1/3),'semantic_dominant':(.2,.7,.1),'template_semantic':(.5,.5,0),'time_dominant':(.2,.2,.6)}
AGG = {'top05':.05,'max':0.,'top10':.1,'top20':.2,'mean':1.}

def fit_scalers(raw, normal_ids):
    x=raw.loc[raw.Node_block_id.astype(str).isin(normal_ids),RAW].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid calibration component scores')
    med=np.median(x,axis=0); mad=np.median(np.abs(x-med),axis=0)
    scale=1.4826*mad; scale=np.where(scale<1e-8,x.std(axis=0),scale); scale=np.where(scale<1e-8,1.,scale)
    return {'median':med,'scale':scale,'sorted':np.sort(x,axis=0)}

def transform(raw,scalers,mode):
    x=raw[RAW].to_numpy(dtype=float)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite raw scores')
    if mode=='robust': return np.maximum((x-scalers['median'])/(scalers['scale']+1e-12),0)
    ref=scalers['sorted']; n=len(ref)
    return np.column_stack([(np.searchsorted(ref[:,j],x[:,j],side='left')+np.searchsorted(ref[:,j],x[:,j],side='right'))/(2*n) for j in range(3)])

class Groups:
    def __init__(self,raw):
        self.codes,self.ids=pd.factorize(raw.Node_block_id.astype(str),sort=True)
        self.counts=np.bincount(self.codes)
        self.starts=np.r_[0,np.cumsum(self.counts)[:-1]]
    def aggregate(self,x,aggregations):
        # Sort by group then descending score, once per weight vector.
        order=np.lexsort((-x,self.codes)); sorted_x=x[order]; codes=self.codes[order]
        rank=np.arange(len(x))-self.starts[codes]
        result={}
        for name in aggregations:
            k=np.maximum(1,np.ceil(self.counts*AGG[name]).astype(int))
            mask=rank<k[codes]
            result[name]=np.bincount(codes[mask],weights=sorted_x[mask],minlength=len(k))/k
        return result

def sample_ids(ids,budget,rng):
    ids=np.array(sorted(ids),dtype=str)
    return set(rng.choice(ids,size=min(len(ids),budget),replace=False).tolist())

def rates(scores,y,thresholds):
    neg=np.sort(scores[y==0]); pos=np.sort(scores[y==1]); t=np.asarray(thresholds)
    fpr=(len(neg)-np.searchsorted(neg,t,side='right'))/len(neg)
    tpr=(len(pos)-np.searchsorted(pos,t,side='right'))/len(pos)
    # Equal class mass: balanced macro-F1, insensitive to sampled class ratio.
    f0=2*(1-fpr)/np.maximum(2*(1-fpr)+fpr+(1-tpr),1e-15)
    f1=2*tpr/np.maximum(2*tpr+fpr+(1-tpr),1e-15)
    return (f0+f1)/2,fpr,tpr

def rank_metrics(y,s):
    if len(np.unique(y))<2: return {'auroc':None,'auprc':None}
    return {'auroc':float(roc_auc_score(y,s)), 'auprc':float(average_precision_score(y,s))}

def select(raw,cal_normal,dev_normal,cal_anom,dev_anom,seed,budget=20,target=.05,min_anom=5):
    if not (0<target<1 and budget>=min_anom>=1): raise ValueError('Invalid calibration settings')
    rng=np.random.default_rng(seed)
    ca=sample_ids(cal_anom,budget,rng); da=sample_ids(dev_anom,budget,rng)
    sc_ok=len(ca)>=min_anom and len(da)>=min_anom
    groups=Groups(raw); ids=groups.ids
    cn=np.asarray(ids.isin(cal_normal)); dn=np.asarray(ids.isin(dev_normal)); cp=np.asarray(ids.isin(ca)); dp=np.asarray(ids.isin(da))
    if not cn.any() or not dn.any(): raise ValueError('No normal calibration/development sequences')
    for mask, expected in [(cn,cal_normal),(dn,dev_normal),(cp,ca),(dp,da)]:
        if int(mask.sum()) != len(expected): raise ValueError('Missing validation sequence scores')
    if np.any((cn.astype(int)+dn+cp+dp)>1): raise ValueError('Overlapping calibration/development IDs')
    scalers=fit_scalers(raw,cal_normal); rows=[]; best_nc=None; best_sc=None; fixed=None
    for norm in ('robust','percentile'):
        x=transform(raw,scalers,norm)
        for name,w in WEIGHTS.items():
            for agg,s in groups.aggregate(x@np.asarray(w),AGG).items():
                spec={'normalization':norm,'weights':name,'aggregation':agg}
                th=float(np.quantile(s[cn],1-target)); fpr=float(np.mean(s[dn]>th))
                nc={**spec,'protocol':'NC','threshold':th,'dev_normal_fpr':fpr,'selection_error':abs(fpr-target)}
                rows.append(nc)
                if fixed is None: fixed={**nc,'protocol':'V2_NC'}
                if best_nc is None or nc['selection_error']<best_nc['selection_error']-1e-12: best_nc=nc.copy()
                if sc_ok:
                    cm=cn|cp; dm=dn|dp; cy=cp[cm].astype(int); dy=dp[dm].astype(int)
                    # Threshold grid uses calibration only, including sampled anomaly scores.
                    c=s[cm]; ts=np.unique(np.r_[np.nextafter(c.min(),-np.inf),np.quantile(c,np.linspace(0,1,101)),s[cp],np.nextafter(c.max(),np.inf)])
                    obj,cf,cr=rates(c,cy,ts); i=int(np.lexsort((-ts,cf,-obj))[0]); sth=float(ts[i])
                    dobj,df,dr=rates(s[dm],dy,[sth]); sc={**spec,'protocol':'SC','threshold':sth,'cal_balanced_macro_f1':float(obj[i]),'dev_balanced_macro_f1':float(dobj[0]),'dev_normal_fpr':float(df[0]),'dev_sample_anomaly_recall':float(dr[0]),**rank_metrics(dy,s[dm])}
                    rows.append(sc)
                    key=(sc['dev_balanced_macro_f1'],-sc['dev_normal_fpr'])
                    if best_sc is None or key>(best_sc['dev_balanced_macro_f1'],-best_sc['dev_normal_fpr']): best_sc=sc.copy()
    selected=[fixed,best_nc]+([best_sc] if best_sc else [])
    audit={'normal_calibration':len(cal_normal),'normal_development':len(dev_normal),'SC_calibration_anomaly_ids':sorted(ca),'SC_development_anomaly_ids':sorted(da),'SC_available':sc_ok,'SC_budget_per_subset':budget,'SC_minimum_per_subset':min_anom,'NC_target_fpr':target,'SC_development_sample_anomaly_prevalence':len(da)/(len(dev_normal)+len(da)), 'SC_objective':'equal-class-mass macro F1','test_used_for_selection':False}
    return selected,pd.DataFrame(rows),audit,scalers

def score_selected(raw,scalers,selected):
    groups=Groups(raw); result={}; cache={}
    for spec in selected:
        norm=spec['normalization']; key=(norm,spec['weights'],spec['aggregation'])
        if norm not in cache: cache[norm]=transform(raw,scalers,norm)
        s=groups.aggregate(cache[norm]@np.asarray(WEIGHTS[spec['weights']]),[spec['aggregation']])[spec['aggregation']]
        result[spec['protocol']]=pd.Series(s,index=groups.ids)
    return result

def evaluate(scores,y,threshold):
    y=np.asarray(y,dtype=int); s=np.asarray(scores,dtype=float); pred=(s>threshold).astype(int)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    return dict(P0=p[0],R0=r[0],F1_0=f[0],P1=p[1],R1=r[1],F1_1=f[1],macro_f1=float(f.mean()),FPR=float(np.mean(pred[y==0])) if (y==0).any() else None,anomaly_prevalence=float(y.mean()),**rank_metrics(y,s))

def run_anomaly_a(args, shared_dir, val_raw, val_cal_normal_ids,val_dev_normal_ids,val_cal_anom_ids,val_dev_anom_ids, score_test, test_df,id_col,label_col):
    # Test scoring callback is invoked only after selected configurations are persisted.
    shared_dir=Path(shared_dir); shared_dir.mkdir(parents=True,exist_ok=True)
    val_raw.to_pickle(shared_dir/'validation_raw_event_scores.pkl')
    selected,grid,audit,scalers=select(val_raw,val_cal_normal_ids,val_dev_normal_ids,val_cal_anom_ids,val_dev_anom_ids,args.seed,args.v3_budget,args.v3_target_fpr,args.v3_min_anom)
    grid.to_csv(shared_dir/'validation_anomaly_search.csv',index=False)
    (shared_dir/'selected_anomaly_configs.json').write_text(json.dumps({'selected':selected,'audit':audit},indent=2,allow_nan=False))
    np.savez_compressed(shared_dir/'anomaly_scalers.npz',**scalers)
    print('[V3] Locked anomaly configurations:',json.dumps(selected,indent=2))
    if not audit['SC_available']: print('[V3] SC skipped: insufficient validation anomalies in one or both temporal subsets.')
    raw=score_test()
    if len(raw)!=len(test_df) or raw.row_index.nunique()!=len(test_df): raise RuntimeError('Test event accounting mismatch')
    if not np.array_equal(raw.Node_block_id.astype(str).to_numpy(),test_df[id_col].astype(str).to_numpy()[raw.row_index.to_numpy(dtype=int)]): raise RuntimeError('Test event/sequence ID mismatch')
    raw.to_pickle(shared_dir/'test_A_raw_event_scores.pkl')
    labels=test_df.assign(_sid=test_df[id_col].astype(str)).groupby('_sid')[label_col].max().astype(int)
    manifest=test_df.assign(_sid=test_df[id_col].astype(str)).groupby('_sid').EventOrder.agg(['min','max','size']).sort_values(['max','min'],kind='mergesort').rename(columns={'min':'start_order','max':'end_order','size':'n_events'})
    manifest.index.name='Node_block_id'; manifest['binary_label']=labels
    counts=raw.groupby(raw.Node_block_id.astype(str)).size().reindex(manifest.index)
    if not np.array_equal(counts.to_numpy(),manifest.n_events.to_numpy()): raise RuntimeError('Incomplete test sequence scoring')
    manifest.to_csv(shared_dir/'manifest_A.csv')
    rows=[]
    for spec in selected:
        s=score_selected(raw,scalers,[spec])[spec['protocol']]
        if set(s.index)!=set(manifest.index): raise RuntimeError('Test sequence accounting mismatch')
        s=s.reindex(manifest.index); y=manifest.binary_label.to_numpy(); pred=(s.to_numpy()>spec['threshold']).astype(int)
        df=manifest.copy(); df['anomaly_score']=s; df['binary_prediction']=pred; df.to_csv(shared_dir/f"test_A_predictions_{spec['protocol']}.csv")
        rows.append({'dataset':args.dataset_name,'scenario':'A',**spec,**evaluate(s,y,spec['threshold'])})
    results=pd.DataFrame(rows); results.to_csv(shared_dir/'anomaly_detection_results_v3.csv',index=False)
    print('\nFINAL V3 ANOMALY RESULTS —',args.dataset_name); print(results[['protocol','P0','R0','F1_0','P1','R1','F1_1','macro_f1','FPR','auroc','auprc']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('[V3 A COMPLETE]',shared_dir)
