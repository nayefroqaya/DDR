"""Copied unchanged from temporal_slm_chronological_v2_final_metrics (same B/C generator as V2).
Order-preserving semi-synthetic log-format drift benchmark.
No test-fitted mapping, clustering, vocabulary or thresholds. Labels are used
ONLY by the benchmark generator to protect known anomalous sequences.
"""
from pathlib import Path
import hashlib
import json
import tempfile
import shutil
import numpy as np
import pandas as pd

NAMES = {'A':'test_A_original','B':'test_B_sudden_drift','C':'test_C_gradual_drift'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def build_event_scenarios(df, id_col, message_col, time_col, label_col, *, seed,
                          sudden_drift_label_window, gradual_low, gradual_high,
                          min_normal_sequences, prefix):
    require(isinstance(prefix,str) and prefix.strip() and prefix.endswith(' '), 'Prefix must be nonempty and end with a space')
    require(0 < gradual_low < gradual_high < 1, 'Expected 0 < gradual_low < gradual_high < 1')
    require(sudden_drift_label_window >= 1, 'Sudden evaluation horizon must be positive')
    base=df.reset_index(drop=True).copy()
    require(base.EventOrder.is_monotonic_increasing and base[time_col].is_monotonic_increasing, 'Input must already be chronological')
    require(not base.duplicated([id_col,'SourceRowId']).any(), 'Duplicate event within a sequence')
    require(base[label_col].isin([0,1]).all(), 'Expected binary labels for benchmark construction')
    require(not base[message_col].astype(str).str.startswith(prefix).any(), 'Drift prefix already exists in source; choose a different prefix before experiments')
    seq=base.groupby(id_col,sort=False).agg(start_order=('EventOrder','min'),end_order=('EventOrder','max'),binary_label=(label_col,'max'),n_events=('EventOrder','size')).reset_index()
    seq=seq.rename(columns={id_col:'Node_block_id'})
    seq.Node_block_id=seq.Node_block_id.astype(str)
    seq=seq.sort_values(['end_order','start_order','Node_block_id'],kind='mergesort').reset_index(drop=True)
    require(not seq.Node_block_id.duplicated().any(), 'Ambiguous sequence ID')
    require(int((seq.binary_label==0).sum())>=min_normal_sequences,'Too few normal sequences for drift benchmark')
    n=len(seq); low=int(np.floor(n*gradual_low)); high=int(np.floor(n*gradual_high))
    require(0<low<high<n-1,'Insufficient sequences for drift intervals')
    pos=seq.index.to_numpy(); seq['scenario_position']=pos; seq['original_position']=pos
    lookup=seq.set_index('Node_block_id').scenario_position
    row_pos=base[id_col].astype(str).map(lookup).to_numpy()
    # For concurrent HDFS blocks, never modify an event at or before the
    # completion-time boundary. Shared source events are left intact so that
    # one real raw event cannot have different representations across blocks.
    boundary=int(seq.loc[low-1,'end_order'])
    row_eligible=(base[label_col].to_numpy()==0) & (~base.SourceRowId.duplicated(keep=False).to_numpy()) & (base.EventOrder.to_numpy()>boundary)
    row_eligible &= (seq.binary_label.to_numpy()[row_pos]==0)
    eligible_seq=np.bincount(row_pos[row_eligible],minlength=n)>0
    # Deterministic uniform draws independent of observed log content and labels.
    # Same seed and positions reproduce the benchmark; probabilities fixed a priori.
    u=np.random.default_rng(seed).random(n)
    p_c=np.clip((pos-low+1)/(high-low+1),0,1)
    p_c[pos<low]=0; p_c[pos>=high]=1
    p_b=(pos>=low).astype(float)
    frames={}; manifests={}; reports={}
    # Keep equivalent text fields coherent for existing baseline loaders.
    text_cols=list(dict.fromkeys([message_col]+[c for c in ('EventTemplate','processed_EventTemplate','Processed_EventTemplate','processed_event_template','Content','content','message','Message','LogMessage','Log') if c in base]))
    event_id_cols=[c for c in ('EventId','EventID','event_id') if c in base]
    for key,p in [('A',np.zeros(n)),('B',p_b),('C',p_c)]:
        selected=(u<p)&eligible_seq
        if key=='A': selected[:]=False
        mask=row_eligible & selected[row_pos]
        changed=np.bincount(row_pos[mask],minlength=n)
        changed_pos=np.flatnonzero(changed)
        out=base.copy()
        if mask.any():
            for col in text_cols:
                require(not base.loc[mask,col].isna().any(), f'Null changed text field {col}')
                out[col]=out[col].astype(object)
                out.loc[mask,col]=prefix+base.loc[mask,col].astype(str)
            # Keep EventId consistent with the rewritten EventTemplate.
            template_col='EventTemplate' if 'EventTemplate' in out else message_col
            changed_templates=out.loc[mask,template_col].astype(str)
            mapping={t:hashlib.md5(t.encode('utf-8')).hexdigest()[:8] for t in changed_templates.unique()}
            require(len(set(mapping.values()))==len(mapping), 'New EventId hash collision')
            for col in event_id_cols:
                require(not set(mapping.values()) & set(base[col].astype(str).unique()), 'New EventId collides with existing ID')
                out[col]=out[col].astype(object)
                out.loc[mask,col]=changed_templates.map(mapping)
        m=seq.copy()
        m['scenario']=key; m['scheduled_probability']=p; m['modified_events']=changed
        m['regime']=np.where(changed>0,'MODIFIED','ORIGINAL')
        m['scenario_label']=np.where(m.binary_label==1,'ANOMALY','NORMAL')
        start=end=None
        if key!='A':
            require(len(changed_pos)>0, f'{key}: no eligible modified sequences; inspect class/provenance distribution')
            start=int(changed_pos[0])
            end=start+sudden_drift_label_window-1 if key=='B' else high
            require(end<n-1, f'{key}: insufficient post-transition data for the configured interval')
            require(start<=end, f'{key}: no realized modification during transition')
            require((changed_pos>end).any(), f'{key}: no modified post-transition normal sequences')
            m.loc[(m.binary_label==0)&m.scenario_position.between(start,end),'scenario_label']='DRIFT'
        m['drift_start_position']=start; m['drift_end_position']=end
        # All provenance, labels, timestamps, order and unmodified rows are exact.
        mutable=set(text_cols+event_id_cols)
        fixed=[c for c in base.columns if c not in mutable]
        pd.testing.assert_frame_equal(out[fixed],base[fixed],check_exact=True)
        pd.testing.assert_frame_equal(out.loc[~mask],base.loc[~mask],check_dtype=False,check_exact=True)
        require(np.array_equal(out[message_col].astype(str).to_numpy()!=base[message_col].astype(str).to_numpy(),mask),'Unexpected text changes')
        require(not (mask & (seq.binary_label.to_numpy()[row_pos]!=0)).any(),'Anomalous sequence was modified')
        require(not (mask & (base.EventOrder.to_numpy()<=boundary)).any(),'Modification before causal boundary')
        require(out.EventOrder.is_monotonic_increasing and out[time_col].is_monotonic_increasing,'Chronology changed')
        if key=='A': pd.testing.assert_frame_equal(out,base,check_exact=True)
        frames[key]=out; manifests[key]=m
        reports[key]={'rows':len(out),'sequences':n,'modified_events':int(mask.sum()),'modified_sequences':int((changed>0).sum()),'scheduled_start_position':low if key!='A' else None,'drift_start_position':start,'drift_end_position':end,'boundary_event_order':boundary if key!='A' else None,'shared_source_rows_excluded':int(base.SourceRowId.duplicated(keep=False).sum()),'all_invariants_passed':True}
    return frames,manifests,{'type':'semi_synthetic_log_format_shift','prefix':prefix,'seed':seed,'schedule':{'sudden_start_fraction':gradual_low,'gradual_start_fraction':gradual_low,'gradual_end_fraction':gradual_high,'sudden_detection_horizon_sequences':sudden_drift_label_window},'scenarios':reports,'labels_used_for_construction_only':True,'test_fitted_transformation':False}


def export_frozen(frames, manifests, meta, output_dir):
    """Publish all three artifacts together; refuse to overwrite a different benchmark."""
    output_dir=Path(output_dir); output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scenario-build-',dir=output_dir.parent) as tmp:
        work=Path(tmp)/'bundle';work.mkdir()
        files={}
        for k,name in NAMES.items():
            fn=name+'.pkl'; mf='manifest_'+k+'.csv'
            frames[k].to_pickle(work/fn)
            manifests[k].to_csv(work/mf,index=False)
            files[k]={'baseline_ready_dataset':str(output_dir/fn),'sequence_manifest':str(output_dir/mf),'dataset_sha256':sha_file(work/fn),'manifest_sha256':sha_file(work/mf)}
        report={**meta,'files':files}
        (work/'scenario_export_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        (work/'README_SCENARIOS.txt').write_text('Use A/B/C PKLs with frozen training and validation. Original chronological event order is preserved. For HDFS evaluate completed sequences in manifest order. BinaryLabel and all manifests are evaluation-only. Do not fit on any test scenario or use its labels for inference. A/B/C share the same source IDs intentionally and are paired scenarios, not independent samples. Use EventTemplate or the corresponding rewritten Content/EventId; rebuild other derived features as needed.\n',encoding='utf-8')
        if output_dir.exists():
            require((output_dir/'scenario_export_summary.json').exists(),'Existing incomplete benchmark folder: archive it before rerunning')
            existing=json.loads((output_dir/'scenario_export_summary.json').read_text())
            require({k:v for k,v in existing.items() if k!='files'}==meta,'Existing scenario protocol differs: archive output folder, do not overwrite')
            for k,name in NAMES.items():
                fn=name+'.pkl';mf='manifest_'+k+'.csv'
                for file,field in [(fn,'dataset_sha256'),(mf,'manifest_sha256')]:
                    require(sha_file(output_dir/file)==existing['files'][k][field],f'Frozen artifact corrupt: {file}')
                pd.testing.assert_frame_equal(pd.read_pickle(output_dir/fn),frames[k],check_exact=True)
                require((output_dir/mf).read_bytes()==(work/mf).read_bytes(),f'Existing manifest differs: {mf}')
            return existing['files']
        work.rename(output_dir)
    return files
