"""Synthetic end-to-end A-only tests using the existing mock encoder."""
from pathlib import Path
import sys,tempfile,json
import numpy as np,pandas as pd,torch,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from smoke_test import MockEncoder,fixture
import main as m
from anomaly_v3 import Groups, select, score_selected, rates

def run():
    torch.set_num_threads(1);m.SentenceTransformer=MockEncoder
    def forbidden(*a,**k): raise AssertionError('A must not construct drift scenarios')
    m.build_event_scenarios=forbidden
    base=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); cfg=yaml.safe_load((base/'config'/'chronological_v3.yaml').read_text())
        cfg['project']['root']=str(tmp);cfg['datasets']['root']=str(tmp/'datasets');cfg['runtime']['cpu_only']=True
        cfg['training'].update(epochs=1,patience=1,window_size=3,batch_size=32,embed_batch_size=16)
        cfg['model'].update(gru_hidden=8,template_embed_dim=4,time_embed_dim=4)
        cfg['controlled_drift'].update(min_normal_sequences=10)
        p=tmp/'config.yaml';p.write_text(yaml.safe_dump(cfg));m.apply_yaml_globals(cfg)
        for family in ['BGL','HDFS']:
            folder=tmp/'datasets'/cfg['datasets']['entries'][family]['split_modes']['chronological']['folder'];fixture(folder,family)
            args=m.config_to_args(cfg,family,str(p),'chronological','A');args.v3_anomaly_only=True;args.v3_budget=20;args.v3_target_fpr=.05;args.v3_min_anom=1
            m.validate_args(args);m.preflight_node_id_leakage_check(args);m.run(args)
            out=Path(args.output_root)/'shared'; report=pd.read_csv(out/'anomaly_detection_results_v3.csv'); assert set(report.protocol)=={'V2_NC','NC','SC'}
            selection=json.loads((out/'selected_anomaly_configs.json').read_text()); assert not selection['audit']['test_used_for_selection']; assert len(pd.read_csv(out/'validation_anomaly_search.csv'))==160
            for name in report.protocol:
                pred=pd.read_csv(out/f'test_A_predictions_{name}.csv');assert len(pred)==40;assert pred.Node_block_id.is_unique;assert pred.end_order.is_monotonic_increasing
            assert not (out/'validation_drift_hyperparameter_search.csv').exists()
            raw=pd.read_pickle(out/'validation_raw_event_scores.pkl'); lab=pd.read_pickle(folder/'val_df.pkl').groupby('Node_block_id').BinaryLabel.max(); ids=sorted(lab.index); a=set(ids[:24]); b=set(ids[24:]); n=set(lab[lab==0].index); z=set(lab[lab==1].index)
            selected,grid,audit,scalers=select(raw,a&n,b&n,a&z,b&z,42,budget=20,min_anom=20); assert not audit['SC_available'];assert len(selected)==2
    raw=pd.DataFrame({'Node_block_id':['b','a','a','b','a']}); g=Groups(raw); x=np.array([4.,1.,3.,2.,2.]); got=g.aggregate(x,['max','mean']);assert np.allclose(got['max'],[3,4]);assert np.allclose(got['mean'],[2,3])
    print('V3 TESTS PASSED (mock BGL/HDFS; SC unavailable path; aggregation)')
if __name__=='__main__':run()
