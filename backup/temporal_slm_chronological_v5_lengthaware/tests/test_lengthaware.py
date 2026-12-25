"""CPU/mock encoder tests for length-aware model and calibration."""
from pathlib import Path
import sys,tempfile,json
import numpy as np,pandas as pd,torch,yaml,joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from smoke_test import MockEncoder,fixture
import main as m
from anomaly_lengthaware import fit_seq_scaler,scale_seq,score_v4,select_v4,SequenceReference
from anomaly_v3 import RAW

def run():
    torch.set_num_threads(1);m.SentenceTransformer=MockEncoder
    torch.manual_seed(42)
    net=m.MultiHeadAttentionGRU(6,8,4,4,8,1,0.,mask_padding=True).eval()
    # Same two real historical events; different amounts of BOS padding.
    sem=torch.randn(1,2,8);dt=torch.tensor([[.2,.3]])
    def inputs(w): return torch.tensor([[1]*(w-2)+[2,3]]),torch.cat([torch.zeros(1,w-2,8),sem],1),torch.cat([torch.zeros(1,w-2),dt],1)
    with torch.no_grad():
        a=net(*inputs(3));b=net(*inputs(10));empty=net(torch.ones(1,10,dtype=torch.long),torch.zeros(1,10,8),torch.zeros(1,10))
    for i in range(3): assert torch.allclose(a[i],b[i],atol=1e-6)
    assert torch.allclose(b[3][:,2:],torch.zeros_like(b[3][:,2:]));assert torch.isfinite(empty[0]).all();assert empty[3][0,0]==1 and empty[3][0,1:].sum()==0
    df=pd.DataFrame({'Node_block_id':['a']*2+['b']*5,'EventOrder':range(7),'t':pd.date_range('2020-01-01',periods=7,freq='s')})
    ts=m.TimeScaler();ts.fit(df,'Node_block_id','t',{'a','b'})
    ds=m.SequenceWindowDataset(df,np.ones((7,8),dtype=np.float32),np.full(7,2),'Node_block_id','t',ts,5,sequence_balanced=True,context_truncation_probability=1.)
    weights=np.array([ds[i][-1] for i in range(7)]);assert np.isclose(weights[:2].sum(),weights[2:].sum());assert np.isclose(weights.mean(),1.)
    for i in range(7):
        z=ds[i];assert (z[0]!=1).sum()<= (i if i<2 else i-2)
    lengths=np.r_[np.ones(50),np.full(50,8),np.full(10,32)];x=np.r_[np.arange(50),np.arange(50)+100,np.arange(10)+500];normal=np.ones(110,dtype=bool)
    refs=fit_seq_scaler(x,lengths,normal);assert set(refs['bins'])=={0,3};assert np.allclose(scale_seq(x,lengths,refs)[:50],scale_seq(x,lengths,refs)[50:100]);assert np.isfinite(scale_seq([1e4],[128],refs)).all()
    # Local prototype fit is activated only for sufficiently supported TRAIN bins.
    data=[]
    for i in range(110):
        for j in range(2 if i<60 else 8): data.append((str(i), 'x' if i%2 else 'y',len(data)))
    f=pd.DataFrame(data,columns=['Node_block_id','EventTemplate','EventOrder'])
    t=np.where(f.EventTemplate=='x',2,3);emb=np.eye(2)[t-2].astype(np.float32)
    ref=SequenceReference(4,2,42,(2,),2,100).fit(f,t,emb,'Node_block_id','EventTemplate',set(f.Node_block_id))
    assert set(ref.length_models)=={(1,2),(3,2)};assert np.isfinite(ref.score(f,t,emb,'Node_block_id','EventTemplate').to_numpy()).all()
    base=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);cfg=yaml.safe_load((base/'config'/'chronological_v5_node_W120_C10.yaml').read_text())
        cfg['project']['root']=str(tmp);cfg['datasets']['root']=str(tmp/'datasets');cfg['runtime']['cpu_only']=True
        cfg['training'].update(epochs=1,patience=1,window_size=3,batch_size=32,embed_batch_size=16)
        cfg['model'].update(gru_hidden=8,template_embed_dim=4,time_embed_dim=4);cfg['controlled_drift']['min_normal_sequences']=8
        # BGL fixture global; true interleaved-node fixture tested separately below.
        spec=cfg['datasets']['entries']['BGL']['split_modes']['chronological'];spec.update(sequence_strategy='global',folder='BGL/global',sequence_window_size=4)
        p=tmp/'config.yaml';p.write_text(yaml.safe_dump(cfg));m.apply_yaml_globals(cfg)
        for family in ['BGL','HDFS']:
            folder=tmp/'datasets'/cfg['datasets']['entries'][family]['split_modes']['chronological']['folder'];fixture(folder,family)
            args=m.config_to_args(cfg,family,str(p),'chronological','A');args.v4_anomaly_only=True;args.v4_budget=50;args.v4_target_fpr=.05;args.v4_min_anom=1;args.v4_fpr_cap=.1;args.v4_blocks=3;args.v4_ks=(2,3,5);args.v4_projection_dim=8;args.v4_fit_cap=100
            m.validate_args(args);m.preflight_node_id_leakage_check(args);m.run(args)
            out=Path(args.output_root)/'shared';report=pd.read_csv(out/'anomaly_detection_results_v5.csv');assert {'UNCOND_NC','NC'}<=set(report.protocol)
            ref=joblib.load(out/'anomaly_reference_v5.joblib');raw=pd.read_pickle(out/'test_A_raw_event_scores.pkl');seq=pd.read_pickle(out/'test_A_sequence_scores.pkl')
            selection=json.loads((out/'selected_anomaly_configs.json').read_text());assert not selection['audit']['test_used_for_selection'];assert selection['audit']['candidate_count']==142
            for spec in ref['selected']:
                pred=pd.read_csv(out/f"test_A_predictions_{spec['protocol']}.csv").set_index('Node_block_id');s=score_v4(raw,seq,ref['event_scalers'],ref['sequence_scalers'],spec).reindex(pred.index);assert np.allclose(s,pred.anomaly_score);assert len(pred)==40
                if spec['protocol']=='SC': assert max(spec['dev_block_fpr'])<=.1+1e-12
            assert (out/'test_length_diagnostics.csv').exists()
            assert not (out/'validation_drift_hyperparameter_search.csv').exists()
            if family=='BGL':
                args.validation_only=True;args.output_root=str(Path(args.output_root)/'validation_only');m.run(args)
                vo=Path(args.output_root)/'shared';assert (vo/'selected_anomaly_configs.json').exists();assert not (vo/'test_A_raw_event_scores.pkl').exists();assert not (vo/'anomaly_detection_results_v5.csv').exists()
    # Validation-only selection, including supported length bins.
    n=320; ids=[f's{i:03}' for i in range(n)]; y=np.arange(n)%5==0;lengths=np.where(np.arange(n)%2==0,4,32);x=np.where(y,10.,np.arange(n)%17/17.)+lengths
    raw=pd.DataFrame({'Node_block_id':ids,**{name:x for name in RAW}});seq=pd.DataFrame({'length':lengths,'end_order':np.arange(n),'frequency':x,'transition':x,'prototype_2':x},index=ids)
    cn={ids[i] for i in range(160) if not y[i]};cp=set(ids[:160])-cn;dn={ids[i] for i in range(160,n) if not y[i]};dp=set(ids[160:])-dn
    a,_,_,_,_=select_v4(raw,seq,cn,dn,cp,dp,42);b,_,_,_,_=select_v4(raw,seq,cn,dn,set(),set(),42)
    assert next(s for s in a if s['protocol']=='NC')==next(s for s in b if s['protocol']=='NC')
    print('V5 TESTS PASSED (padding invariance, sequence weights, length scaling, mock BGL/HDFS, validation-only NC, score replay)')
if __name__=='__main__':run()
