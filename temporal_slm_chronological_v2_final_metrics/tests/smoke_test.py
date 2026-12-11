"""Synthetic end-to-end test. Uses a deterministic mock encoder, not real MiniLM."""
from pathlib import Path
import sys, tempfile, hashlib
import numpy as np, pandas as pd, torch, yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import main as m
from evaluate_baseline import evaluate

class MockEncoder:
    def __init__(self,*args,**kwargs):pass
    def encode(self,texts,**kwargs):
        x=np.stack([np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8],16)).normal(size=8) for t in texts]).astype(np.float32)
        return x/np.linalg.norm(x,axis=1,keepdims=True)

def fixture(folder,family):
    folder.mkdir(parents=True,exist_ok=True); order=0
    for split,n in [('train',36),('val',48),('test',40)]:
        rows=[]
        for i in range(n):
            y=int(i%11==10); length=(1+i%4) if family=='HDFS' else 4
            for j in range(length):
                rows.append({'Node_block_id':f'{family}_{split}_{i}','SourceRowId':order,'EventOrder':order,'BinaryLabel':y,'EventTemplate':f'{"error" if y else ("alpha" if i%2 else "beta")}_{j%3}', '_ParsedTimestamp':pd.Timestamp('2020-01-01',tz='UTC')+pd.Timedelta(seconds=order)})
                order+=1
        pd.DataFrame(rows).to_pickle(folder/f'{split}_df.pkl')

def run():
    torch.set_num_threads(1);m.SentenceTransformer=MockEncoder
    base=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);cfg=yaml.safe_load((base/'config'/'chronological_v2.yaml').read_text())
        cfg['project']['root']=str(tmp);cfg['datasets']['root']=str(tmp/'datasets');cfg['runtime']['cpu_only']=True
        cfg['training'].update(epochs=1,patience=1,window_size=3,batch_size=32,embed_batch_size=16)
        cfg['model'].update(gru_hidden=8,template_embed_dim=4,time_embed_dim=4)
        cfg['controlled_drift'].update(min_normal_sequences=10,sudden_drift_label_window=6)
        cfg['drift'].update(reference_window=5,recent_window=3)
        cfg['validation']['drift_tuning']={'combined_quantiles':[.95],'component_quantiles':[.95],'min_component_agreement':[1],'min_coherence':[.7],'persistence':[1]}
        p=tmp/'config.yaml';p.write_text(yaml.safe_dump(cfg));m.apply_yaml_globals(cfg)
        for family in ['BGL','HDFS']:
            folder=tmp/'datasets'/family/f'2_{family}_Chrono_Splitted_Datasets';fixture(folder,family)
            args=m.config_to_args(cfg,family,str(p),'chronological','all');m.validate_args(args);m.preflight_node_id_leakage_check(args)
            m.run(args)
            out=Path(args.output_root); summary=pd.read_csv(out/'shared'/'paper_metrics_summary_v2_final.csv'); assert len(summary)==6
            assert set(summary.columns)=={"split_protocol","scenario","scenario_name","mode","class0_precision","class0_recall","class0_f1","anomaly_precision","anomaly_recall","anomaly_f1","post_change_false_anomaly_rate","drift_detected","detection_delay_sequences","false_drift_alarms_per_1000_pre_change_sequences"}
            assert summary.loc[summary.scenario=='A','drift_detected'].isna().all()
            ad=pd.read_csv(out/'shared'/'anomaly_detection_results.csv')
            dd=pd.read_csv(out/'shared'/'drift_detection_results.csv')
            assert len(ad)==6 and len(dd)==4 and set(dd.scenario)=={'B','C'}
            assert not any('stabili' in c for c in summary.columns)
            assert not any('drift_detected' in c for c in ad.columns)
            assert not any('anomaly_f1' in c for c in dd.columns)
            assert not list(out.glob('*/adaptation_metrics_*.json'))
            for k in ['A','B','C']:
                import json
                mm=json.loads((out/k/'metrics.json').read_text())
                assert 'adaptation' not in mm['drift_adaptive']
                assert 'adaptation' not in mm['non_adaptive']
            for k in ['A','B','C']:
                manifest=pd.read_csv(out/'scenario_datasets'/f'manifest_{k}.csv'); pred=pd.read_csv(out/k/'test_predictions_DRIFT_ADAPTIVE.csv'); assert len(manifest)==40
                mm=evaluate(manifest,pred); assert np.isfinite(mm['anomaly_f1'])
                selected=summary[(summary.scenario==k)&(summary['mode']=='drift_adaptive')].iloc[0]
                for name,value in mm.items():
                    if value is not None: assert np.isclose(selected[name],value), (name,selected[name],value)
                score=pred['scored_events'];assert (score==pred['n_events']).all()
            # Inject provenance leak and verify preflight rejects it.
            q=folder/'test_df.pkl';df=pd.read_pickle(q);df.loc[0,'SourceRowId']=0;df.to_pickle(q)
            try:m.preflight_node_id_leakage_check(args)
            except ValueError:pass
            else:raise AssertionError('Expected overlap rejection')
    print('SMOKE TEST PASSED (mock encoder, BGL and HDFS)')

if __name__=='__main__':run()
