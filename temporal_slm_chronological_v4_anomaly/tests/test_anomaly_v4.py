"""Synthetic end-to-end tests, deterministic mock encoder, CPU only."""
from pathlib import Path
import sys,tempfile,json
import numpy as np,pandas as pd,torch,yaml,joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from smoke_test import MockEncoder,fixture
import main as m
from anomaly_v4 import SequenceReference, sequence_arrays, select_v4, score_v4

def run():
    torch.set_num_threads(1);m.SentenceTransformer=MockEncoder
    def forbidden(*a,**k): raise AssertionError('A must not construct drift scenarios')
    m.build_event_scenarios=forbidden
    base=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); cfg=yaml.safe_load((base/'config'/'chronological_v4.yaml').read_text())
        cfg['project']['root']=str(tmp);cfg['datasets']['root']=str(tmp/'datasets');cfg['runtime']['cpu_only']=True
        cfg['training'].update(epochs=1,patience=1,window_size=3,batch_size=32,embed_batch_size=16)
        cfg['model'].update(gru_hidden=8,template_embed_dim=4,time_embed_dim=4)
        cfg['controlled_drift'].update(min_normal_sequences=10)
        p=tmp/'config.yaml';p.write_text(yaml.safe_dump(cfg));m.apply_yaml_globals(cfg)
        for family in ['BGL','HDFS']:
            folder=tmp/'datasets'/cfg['datasets']['entries'][family]['split_modes']['chronological']['folder'];fixture(folder,family)
            args=m.config_to_args(cfg,family,str(p),'chronological','A');args.v4_anomaly_only=True;args.v4_budget=50;args.v4_target_fpr=.05;args.v4_min_anom=1;args.v4_fpr_cap=.1;args.v4_blocks=3;args.v4_ks=(2,3,5);args.v4_projection_dim=8;args.v4_fit_cap=100
            m.validate_args(args);m.preflight_node_id_leakage_check(args);m.run(args)
            out=Path(args.output_root)/'shared'; report=pd.read_csv(out/'anomaly_detection_results_v4.csv'); assert {'V2_NC','NC'}<=set(report.protocol)
            selection=json.loads((out/'selected_anomaly_configs.json').read_text()); assert not selection['audit']['test_used_for_selection']; assert selection['audit']['candidate_count']==142
            for name in report.protocol:
                pred=pd.read_csv(out/f'test_A_predictions_{name}.csv');assert len(pred)==40;assert pred.Node_block_id.is_unique;assert pred.end_order.is_monotonic_increasing
            assert not (out/'validation_drift_hyperparameter_search.csv').exists()
            ref=joblib.load(out/'anomaly_reference_v4.joblib');train=pd.read_pickle(folder/'train_df.pkl'); labs=train.groupby('Node_block_id').BinaryLabel.max(); assert all(labs.loc[ref['reference'].fit_ids]==0)
            raw=pd.read_pickle(out/'test_A_raw_event_scores.pkl');seq=pd.read_pickle(out/'test_A_sequence_scores.pkl')
            for spec in ref['selected']:
                s=score_v4(raw,seq,ref['event_scalers'],ref['sequence_scalers'],spec)
                pred=pd.read_csv(out/f"test_A_predictions_{spec['protocol']}.csv").set_index('Node_block_id');assert np.allclose(s.reindex(pred.index),pred.anomaly_score)
                if spec['protocol']=='SC': assert max(spec['dev_block_fpr'])<=.1+1e-12
            vraw=pd.read_pickle(out/'validation_raw_event_scores.pkl');vseq=pd.read_pickle(out/'validation_sequence_scores.pkl'); lab=pd.read_pickle(folder/'val_df.pkl').groupby('Node_block_id').BinaryLabel.max(); order=vseq.sort_values('end_order').index; a=set(order[:24]);b=set(order[24:]);n=set(lab[lab==0].index); z=set(lab[lab==1].index)
            selected,grid,audit,_,_=select_v4(vraw,vseq,a&n,b&n,a&z,b&z,42,budget=50,min_anom=20);assert not audit['SC_available'];assert len(selected)==2
    # Interleaved raw event IDs; expected transitions restart at BOS for every sequence.
    df=pd.DataFrame({'Node_block_id':['a','b','a','b'],'EventTemplate':['x','y','y','x'],'EventOrder':[0,1,2,3]}); t=np.array([2,3,3,2]); emb=np.eye(2)[[0,1,1,0]]
    ids,lens,_,_,group,keys,end=sequence_arrays(df,t,emb,'Node_block_id','EventTemplate',4,np.eye(2));assert list(ids)==['a','b'];assert list(keys)==[6,11,7,14];assert list(lens)==[2,2]
    ref=SequenceReference(4,2,42,(1,),2,10).fit(df,t,emb,'Node_block_id','EventTemplate',{'a'});assert set(ref.fit_ids)=={'a'}; assert set(ref.transition_keys)=={6,11}; scored=ref.score(df,t,emb,'Node_block_id','EventTemplate');assert np.isfinite(scored.to_numpy()).all()
    # Explicit three-block validation fixture, all thresholds/normalizers fitted on CAL.
    from anomaly_v3 import RAW
    n=240; ids=[f's{i:03}' for i in range(n)]; y=np.arange(n)%5==0
    x=np.where(y,10.,np.arange(n)%17/17.)
    raw=pd.DataFrame({'Node_block_id':ids,**{name:x for name in RAW}})
    seq=pd.DataFrame({'length':np.ones(n,dtype=int),'end_order':np.arange(n),'frequency':x,'transition':x,'prototype_2':x},index=ids)
    cn={ids[i] for i in range(120) if not y[i]}; cp=set(ids[:120])-cn
    dn={ids[i] for i in range(120,n) if not y[i]}; dp=set(ids[120:])-dn
    selected,grid,audit,_,_=select_v4(raw,seq,cn,dn,cp,dp,42,budget=50,min_anom=5)
    assert audit['NC_temporal_blocks']==audit['SC_temporal_blocks']==audit['calibration_temporal_blocks']==3
    sc=next(s for s in selected if s['protocol']=='SC'); assert sc['dev_sample_anomaly_recall']==1 and max(sc['dev_block_fpr'])<=.1
    # NC is unchanged when anomaly labels/IDs are unavailable.
    sel2,_,_,_,_=select_v4(raw,seq,cn,dn,set(),set(),42,budget=50,min_anom=5)
    assert next(s for s in selected if s['protocol']=='NC')==next(s for s in sel2 if s['protocol']=='NC')
    print('V4 TESTS PASSED (mock BGL/HDFS, no cross-sequence transitions, normal-fit IDs, saved score replay, SC constraints/unavailable path)')
if __name__=='__main__':run()
