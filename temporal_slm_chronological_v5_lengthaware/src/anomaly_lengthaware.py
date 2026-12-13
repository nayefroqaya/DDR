"""A-only hybrid sequence scoring. Fit on normal TRAIN-fit; lock using VAL only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
from anomaly_v3 import Groups, WEIGHTS, AGG, fit_scalers, transform, sample_ids, rates, rank_metrics, evaluate


def sequence_arrays(df, template_ids, embeddings, id_col, message_col, vocab_size, projection, mask=None):
    """One row per complete sequence. No label input, no cross-sequence transition."""
    ix = np.arange(len(df)) if mask is None else np.flatnonzero(mask)
    if not len(ix): raise ValueError('Empty sequence feature input')
    codes, ids = pd.factorize(df[id_col].iloc[ix].astype(str), sort=True)
    t = np.asarray(template_ids, dtype=np.int64)[ix]
    if np.any((t < 0) | (t >= vocab_size)): raise ValueError('Invalid template IDs')
    n = len(ids); lengths = np.bincount(codes, minlength=n)
    counts = csr_matrix((np.ones(len(ix), dtype=np.float64), (codes,t)), shape=(n,vocab_size))
    counts.sum_duplicates()
    # Encode each distinct text only once, preserving the semantics of unseen templates.
    text_codes, text_unique = pd.factorize(df[message_col].iloc[ix].astype(str),sort=False)
    first = np.full(len(text_unique), len(ix),dtype=np.int64)
    np.minimum.at(first,text_codes,np.arange(len(ix)))
    projected = np.asarray(embeddings[ix[first]],dtype=np.float32) @ projection
    text_counts = csr_matrix((np.ones(len(ix),dtype=np.float32),(codes,text_codes)),shape=(n,len(text_unique)))
    vectors = np.asarray(text_counts @ projected,dtype=np.float32) / lengths[:,None].astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    eo=df.EventOrder.to_numpy(dtype=np.int64)[ix]
    order=np.lexsort((eo,codes)); group=codes[order]; curr=t[order]
    prev=np.r_[1,curr[:-1]]; prev[np.r_[True,group[1:]!=group[:-1]]]=1 # BOS
    keys=prev*vocab_size+curr
    end=np.full(n,-1,dtype=np.int64); np.maximum.at(end,codes,eo)
    return ids, lengths, counts, vectors, group, keys, end


class SequenceReference:
    def __init__(self, vocab_size, embedding_dim, seed, ks=(10,20,50), projection_dim=64, fit_cap=100000):
        self.vocab_size=int(vocab_size); self.seed=int(seed); self.ks=tuple(sorted(set(map(int,ks))))
        self.fit_cap=int(fit_cap)
        if not self.ks or min(self.ks)<1 or self.fit_cap<max(self.ks) or projection_dim<1: raise ValueError('Invalid prototype settings')
        rng=np.random.default_rng(seed)
        # Fixed random projection, independent of validation and test.
        self.projection = (rng.normal(size=(embedding_dim,projection_dim))/np.sqrt(projection_dim)).astype(np.float32)
    def fit(self, df, templates, embeddings, id_col, message_col, fit_ids):
        mask=df[id_col].astype(str).isin(fit_ids).to_numpy()
        ids,lens,counts,vectors,group,keys,end=sequence_arrays(df,templates,embeddings,id_col,message_col,self.vocab_size,self.projection,mask)
        if set(ids)!=set(fit_ids): raise ValueError('Reference training ID mismatch')
        freq=np.asarray(counts.sum(axis=0)).ravel()+.5
        self.freq=freq/freq.sum()
        self.transition_keys,self.transition_counts=np.unique(keys,return_counts=True)
        self.prev_counts=np.bincount(keys//self.vocab_size,minlength=self.vocab_size)
        self.fit_ids=sorted(fit_ids)
        rng=np.random.default_rng(self.seed); subset=rng.choice(len(ids),min(len(ids),self.fit_cap),replace=False)
        self.prototype_fit_ids=sorted(ids[subset].tolist()); self.models={}
        for k in sorted(set(min(k,len(subset)) for k in self.ks)):
            km=MiniBatchKMeans(n_clusters=k,random_state=self.seed,n_init=3,batch_size=min(2048,len(subset)),max_iter=100)
            km.fit(vectors[subset]); self.models[k]=km.cluster_centers_.astype(np.float32)
        # Match prototypes to sequence-length regimes when supported by normal TRAIN-fit.
        self.length_models={}; self.length_fit_counts={}
        buckets=length_buckets(lens)
        for b in np.unique(buckets):
            available=np.flatnonzero(buckets==b)
            self.length_fit_counts[int(b)]=int(len(available))
            if len(available)<40: continue
            chosen=rng.choice(available,min(len(available),self.fit_cap),replace=False)
            for k in self.models:
                if len(chosen)<max(40,2*k): continue
                km=MiniBatchKMeans(n_clusters=k,random_state=self.seed,n_init=3,batch_size=min(2048,len(chosen)),max_iter=100)
                km.fit(vectors[chosen]); self.length_models[(int(b),k)]=km.cluster_centers_.astype(np.float32)
        return self
    def score(self, df, templates, embeddings, id_col, message_col):
        ids,lens,counts,vectors,group,keys,end=sequence_arrays(df,templates,embeddings,id_col,message_col,self.vocab_size,self.projection)
        # Exact sparse Jensen-Shannon divergence from global normal template distribution.
        coo=counts.tocoo(); p=coo.data/lens[coo.row]; q=self.freq[coo.col]; mid=.5*(p+q)
        contribution=.5*(p*np.log(p/mid)+q*np.log(q/mid)-q*np.log(2.))
        js=np.maximum(.5*np.log(2.)+np.bincount(coo.row,weights=contribution,minlength=len(ids)),0.)
        pos=np.searchsorted(self.transition_keys,keys); safe=np.minimum(pos,len(self.transition_keys)-1)
        matched=(pos<len(self.transition_keys)) & (self.transition_keys[safe]==keys)
        c=np.where(matched,self.transition_counts[safe],0)
        prob=(c+.5)/(self.prev_counts[keys//self.vocab_size]+.5*self.vocab_size)
        surprise=-np.log(prob)
        trans=np.bincount(group,weights=surprise,minlength=len(ids))/lens
        result=pd.DataFrame({'length':lens,'end_order':end,'frequency':js,'transition':trans},index=ids)
        for k,centers in self.models.items():
            _,dist=pairwise_distances_argmin_min(vectors,centers,metric='euclidean')
            buckets=length_buckets(lens)
            for (b,kk),local_centers in self.length_models.items():
                mask=buckets==b
                if kk==k and mask.any():
                    _,local=pairwise_distances_argmin_min(vectors[mask],local_centers,metric='euclidean')
                    dist[mask]=local
            result[f'prototype_{k}']=dist
        if not np.isfinite(result.to_numpy()).all(): raise ValueError('Nonfinite sequence scores')
        return result


def length_buckets(length): return np.floor(np.log2(np.asarray(length))).astype(int)


def fit_seq_scaler(values,lengths,mask,minimum=40):
    v=np.asarray(values,dtype=float); b=length_buckets(lengths); mask=np.asarray(mask,dtype=bool)
    if not mask.any(): raise ValueError('No normal calibration data')
    def ref(x, floor=1e-8):
        med=float(np.median(x)); scale=max(float(1.4826*np.median(np.abs(x-med))),float(np.quantile(x,.95)-med)/1.645, floor)
        return med,scale
    overall=ref(v[mask])
    counts={int(k):int(np.sum(mask&(b==k))) for k in np.unique(b[mask])}
    return {'global':overall,'bins':{k:ref(v[mask&(b==k)], max(overall[1]*.01,1e-8)) for k,n in counts.items() if n>=minimum},'counts':counts}


def scale_seq(values,lengths,ref):
    v=np.asarray(values,dtype=float); b=length_buckets(lengths); m,s=ref['global']; z=(v-m)/s
    for k,(m,s) in ref['bins'].items(): z[b==k]=(v[b==k]-m)/s
    return np.arcsinh(z)  # signed monotone tail compression; do not collapse below-median ranks


def event_candidates(raw,scalers):
    g=Groups(raw)
    for norm in ('robust','percentile'):
        x=transform(raw,scalers,norm)
        for name,w in WEIGHTS.items():
            for agg,s in g.aggregate(x@np.asarray(w),AGG).items():
                yield {'normalization':norm,'weights':name,'aggregation':agg,'kind':'event'},s


def blocks_in_completion_order(seq,mask,nblocks,min_normal=20,normal=None):
    ix=np.flatnonzero(mask); ix=ix[np.argsort(seq.end_order.to_numpy()[ix],kind='stable')]
    if normal is None: normal=mask
    for k in range(min(nblocks,len(ix)),0,-1):
        blocks=np.array_split(ix,k)
        if all(np.sum(normal[x])>=min_normal for x in blocks) or k==1: return blocks
    raise ValueError('No validation blocks')


def balanced_f1(fpr,tpr):
    return .5*(2*(1-fpr)/np.maximum(2*(1-fpr)+fpr+1-tpr,1e-15)+2*tpr/np.maximum(2*tpr+fpr+1-tpr,1e-15))


def select_v4(raw,seq,cal_normal,dev_normal,cal_anom,dev_anom,seed,budget=50,target=.05,min_anom=5,cap=.10,nblocks=3):
    if not (0<target<=cap<1 and budget>=min_anom>=1 and nblocks>=1): raise ValueError('Invalid V4 calibration settings')
    g=Groups(raw); ids=g.ids
    if not seq.index.is_unique or set(ids)!=set(seq.index): raise ValueError('Sequence/event scores mismatch')
    seq=seq.reindex(ids); rng=np.random.default_rng(seed)
    ca=sample_ids(cal_anom,budget,rng); da=sample_ids(dev_anom,budget,rng)
    cn,dn,cp,dp=[np.asarray(ids.isin(s)) for s in (cal_normal,dev_normal,ca,da)]
    for mask,expected in [(cn,cal_normal),(dn,dev_normal),(cp,ca),(dp,da)]:
        if int(mask.sum())!=len(expected): raise ValueError('Missing validation sequences')
    if not cn.any() or not dn.any() or np.any(cn.astype(int)+dn+cp+dp>1): raise ValueError('Invalid validation subsets')
    # NC blocks depend on normal IDs only, not the sampled anomaly labels.
    ncblocks=blocks_in_completion_order(seq,dn,nblocks)
    scblocks=blocks_in_completion_order(seq,dn|dp,nblocks,normal=dn)
    calblocks=blocks_in_completion_order(seq,cn|cp,nblocks,normal=cn)
    sc_ok=len(ca)>=min_anom and len(da)>=min_anom
    scalers=fit_scalers(raw,cal_normal); refs={}; features={}
    for name in ['frequency','transition']+[c for c in seq if c.startswith('prototype_')]:
        refs[name]=fit_seq_scaler(seq[name],seq.length,cn); features[name]=scale_seq(seq[name],seq.length,refs[name])
    lengths=seq.length.to_numpy(); rows=[]; best_nc=None; best_sc=None; fixed=None
    def consider(spec,s):
        nonlocal best_nc,best_sc,fixed
        s=np.asarray(s,dtype=float)
        if not np.isfinite(s).all(): raise ValueError('Nonfinite candidate score')
        th=float(np.quantile(s[cn],1-target)); fprs=[float(np.mean(s[x]>th)) for x in ncblocks]
        fpr=float(np.mean(s[dn]>th)); err=float(np.mean(np.abs(np.asarray(fprs)-target)))
        nc={**spec,'protocol':'NC','threshold':th,'dev_normal_fpr':fpr,'dev_block_fpr':fprs,'selection_error':err}
        rows.append(nc)

        if best_nc is None or (err,max(fprs))<(best_nc['selection_error'],max(best_nc['dev_block_fpr'])): best_nc=nc.copy()
        if not sc_ok: return
        cm=cn|cp; dm=dn|dp; cy=cp[cm].astype(int); dy=dp[dm].astype(int)
        # Calibration-only threshold proposals, subject to FPR constraints in each calibration time block.
        c=s[cm]; ts=np.unique(np.r_[np.quantile(c,np.linspace(0,1,101)),np.quantile(s[cn],np.linspace(1-cap,1,51)),s[cp],np.nextafter(c.max(),np.inf)])
        obj,cf,cr=rates(c,cy,ts)
        feas=cf<=cap+1e-12
        for x in calblocks:
            neg=np.sort(s[x[cn[x]]]); feas &= (len(neg)-np.searchsorted(neg,ts,side='right'))/len(neg)<=cap+1e-12
        candidates=np.flatnonzero(feas)
        if not len(candidates): return
        i=candidates[np.lexsort((-ts[candidates],cf[candidates],-obj[candidates]))[0]]; sth=float(ts[i])
        dobj,df,dr=rates(s[dm],dy,[sth]); bf=[]; bo=[]
        for x in scblocks:
            ff=float(np.mean(s[x[dn[x]]]>sth)); bf.append(ff)
            pp=x[dp[x]]
            if len(pp)>=2: bo.append(float(balanced_f1(ff,float(np.mean(s[pp]>sth)))))
        feasible=bool(df[0]<=cap+1e-12 and max(bf)<=cap+1e-12)
        objective=.5*float(dobj[0])+.5*(min(bo) if bo else float(dobj[0]))
        sc={**spec,'protocol':'SC','threshold':sth,'cal_balanced_macro_f1':float(obj[i]),'cal_normal_fpr':float(cf[i]),'dev_balanced_macro_f1':float(dobj[0]),'dev_normal_fpr':float(df[0]),'dev_block_fpr':bf,'dev_sample_anomaly_recall':float(dr[0]),'selection_objective':objective,'feasible':feasible,**rank_metrics(dy,s[dm])}
        rows.append(sc)
        if feasible and (best_sc is None or (objective,-float(df[0]))>(best_sc['selection_objective'],-best_sc['dev_normal_fpr'])): best_sc=sc.copy()
    event_bases={}
    for spec,s in event_candidates(raw,scalers):
        if fixed is None:
            # Unconditioned V4-style scoring reference on the newly trained model.
            th=float(np.quantile(s[cn],1-target)); fprs=[float(np.mean(s[x]>th)) for x in ncblocks]
            fixed={**spec,'protocol':'UNCOND_NC','threshold':th,'dev_normal_fpr':float(np.mean(s[dn]>th)),'dev_block_fpr':fprs,'selection_error':float(np.mean(np.abs(np.asarray(fprs)-target)))}
        name='len_event_'+spec['normalization']+'_'+spec['weights']+'_'+spec['aggregation']
        refs[name]=fit_seq_scaler(s,lengths,cn)
        consider({**spec,'kind':'length_event','length_ref':name},scale_seq(s,lengths,refs[name]))
        if spec['normalization']=='robust' and spec['weights'] in ('v2','balanced','time_dominant') and spec['aggregation'] in ('top05','max'):
            key=spec['weights']+'_'+spec['aggregation']; refs['event_'+key]=fit_seq_scaler(s,lengths,cn); event_bases[key]=scale_seq(s,lengths,refs['event_'+key])
    for name,s in features.items(): consider({'kind':'sequence','signal':name},s)
    for p in [c for c in features if c.startswith('prototype_')]:
        # Equal-scale fusion: three sequence channels, and three predefined contextual/sequence mixtures.
        seq_s=(features[p]+features['frequency']+features['transition'])/3
        consider({'kind':'fusion','prototype':p,'event_base':None,'event_weight':0.},seq_s)
        for name,e in event_bases.items():
            for w in (.25,.5,.75): consider({'kind':'fusion','prototype':p,'event_base':name,'event_weight':w},w*e+(1-w)*seq_s)
    selected=[fixed,best_nc]+([best_sc] if best_sc is not None else [])
    audit={'normal_calibration':len(cal_normal),'normal_development':len(dev_normal),'SC_calibration_anomaly_ids':sorted(ca),'SC_development_anomaly_ids':sorted(da),'SC_budget_per_subset':budget,'SC_available':best_sc is not None,'SC_enough_labels':sc_ok,'SC_FPR_cap':cap,'NC_target_fpr':target,'NC_temporal_blocks':len(ncblocks),'SC_temporal_blocks':len(scblocks),'calibration_temporal_blocks':len(calblocks),'test_used_for_selection':False,'candidate_count':sum(r['protocol']=='NC' for r in rows),'length_calibration_counts':{int(k):int(np.sum(cn&(length_buckets(lengths)==k))) for k in np.unique(length_buckets(lengths))},'length_minimum_calibration':40,'length_fallback':'global normal CAL reference'}
    return selected,pd.DataFrame(rows),audit,scalers,refs


def score_v4(raw,seq,scalers,refs,spec):
    g=Groups(raw); seq=seq.reindex(g.ids); lengths=seq.length.to_numpy()
    def event(norm,w,agg): return g.aggregate(transform(raw,scalers,norm)@np.asarray(WEIGHTS[w]),[agg])[agg]
    def signal(name): return scale_seq(seq[name],lengths,refs[name])
    if spec['kind']=='event': s=event(spec['normalization'],spec['weights'],spec['aggregation'])
    elif spec['kind']=='length_event': s=scale_seq(event(spec['normalization'],spec['weights'],spec['aggregation']),lengths,refs[spec['length_ref']])
    elif spec['kind']=='sequence': s=signal(spec['signal'])
    else:
        s=(signal(spec['prototype'])+signal('frequency')+signal('transition'))/3
        w=spec['event_weight']
        if w:
            name=spec['event_base']; weight,agg=name.rsplit('_',1)
            e=scale_seq(event('robust',weight,agg),lengths,refs['event_'+name]); s=w*e+(1-w)*s
    return pd.Series(s,index=g.ids)


def run_anomaly_a(args,shared_dir,val_raw,val_seq,cal_normal,dev_normal,cal_anom,dev_anom,score_test,test_df,id_col,label_col,reference):
    out=Path(shared_dir); out.mkdir(parents=True,exist_ok=True)
    val_raw.to_pickle(out/'validation_raw_event_scores.pkl'); val_seq.to_pickle(out/'validation_sequence_scores.pkl')
    selected,grid,audit,scalers,refs=select_v4(val_raw,val_seq,cal_normal,dev_normal,cal_anom,dev_anom,args.seed,args.v4_budget,args.v4_target_fpr,args.v4_min_anom,args.v4_fpr_cap,args.v4_blocks)
    audit['prototype_training_length_counts']=reference.length_fit_counts
    audit['length_specific_prototype_models']=[{'length_min':2**b,'length_max':2**(b+1)-1,'k':k} for b,k in sorted(reference.length_models)]
    grid.to_csv(out/'validation_anomaly_search.csv',index=False)
    (out/'selected_anomaly_configs.json').write_text(json.dumps({'selected':selected,'audit':audit},indent=2,allow_nan=False))
    joblib.dump({'reference':reference,'event_scalers':scalers,'sequence_scalers':refs,'selected':selected},out/'anomaly_reference_v5.joblib',compress=3)
    print('[V5] Locked anomaly configurations:',json.dumps(selected,indent=2)); print('[V5] Candidate count:',audit['candidate_count'])
    if not audit['SC_available']: print('[V5] SC skipped: insufficient labels or no feasible validation candidate.')
    if getattr(args, "validation_only", False):
        print("[V5 VALIDATION COMPLETE; TEST NOT SCORED]", out)
        return
    raw,seq=score_test()
    ix=raw.row_index.to_numpy(dtype=int)
    if len(raw)!=len(test_df) or not np.array_equal(np.sort(ix),np.arange(len(test_df))): raise RuntimeError('Test event accounting mismatch')
    if not np.array_equal(raw.Node_block_id.astype(str).to_numpy(),test_df[id_col].astype(str).to_numpy()[ix]): raise RuntimeError('Test event/sequence ID mismatch')
    raw.to_pickle(out/'test_A_raw_event_scores.pkl'); seq.to_pickle(out/'test_A_sequence_scores.pkl')
    manifest=test_df.assign(_sid=test_df[id_col].astype(str)).groupby('_sid').EventOrder.agg(['min','max','size']).sort_values(['max','min'],kind='mergesort').rename(columns={'min':'start_order','max':'end_order','size':'n_events'})
    manifest.index.name='Node_block_id'; manifest['binary_label']=test_df.assign(_sid=test_df[id_col].astype(str)).groupby('_sid')[label_col].max().astype(int)
    if set(seq.index)!=set(manifest.index) or not np.array_equal(seq.length.reindex(manifest.index),manifest.n_events): raise RuntimeError('Test sequence accounting mismatch')
    manifest.to_csv(out/'manifest_A.csv'); rows=[]; length_rows=[]
    for spec in selected:
        s=score_v4(raw,seq,scalers,refs,spec).reindex(manifest.index); y=manifest.binary_label.to_numpy()
        pred=(s.to_numpy()>spec['threshold']).astype(int); df=manifest.copy(); df['anomaly_score']=s; df['binary_prediction']=pred; df.to_csv(out/f"test_A_predictions_{spec['protocol']}.csv")
        rows.append({'dataset':args.dataset_name,'scenario':'A',**spec,**evaluate(s,y,spec['threshold'])})
        buckets=length_buckets(manifest.n_events)
        for b in np.unique(buckets):
            m=buckets==b; yt=y[m]; st=s.to_numpy()[m]; pt=pred[m]
            length_rows.append({'protocol':spec['protocol'],'length_min':int(2**int(b)),'length_max':int(2**(int(b)+1)-1),'sequences':int(m.sum()),'normal':int((yt==0).sum()),'anomalous':int((yt==1).sum()),'FPR':float(pt[yt==0].mean()) if (yt==0).any() else None,'recall':float(pt[yt==1].mean()) if (yt==1).any() else None,**rank_metrics(yt,st)})
    pd.DataFrame(length_rows).to_csv(out/'test_length_diagnostics.csv',index=False)
    report=pd.DataFrame(rows); report.to_csv(out/'anomaly_detection_results_v5.csv',index=False)
    print('\nFINAL V5 ANOMALY RESULTS —',args.dataset_name); print(report[['protocol','P0','R0','F1_0','P1','R1','F1_1','macro_f1','FPR','auroc','auprc']].to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('[V5 A COMPLETE]',out)
