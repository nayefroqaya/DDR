"""Synthetic end-to-end interleaved-node regression (mock semantic encoder)."""
from pathlib import Path
import sys, tempfile
import numpy as np
import pandas as pd
import torch
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from smoke_test import MockEncoder
import main as m
import prepare_nodeaware as p
from node_window_audit import audit_node_windows


def run():
    torch.set_num_threads(1)
    m.SentenceTransformer=MockEncoder
    base=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        d=Path(d); n=3000; i=np.arange(n)
        # Three interleaved nodes with occasional sequence anomalies.
        node=i%3; per_node=i//3; label=(per_node//4%11==10)&(per_node%4==0)
        raw=pd.DataFrame({'Node': ['node'+str(x) for x in node], 'Timestamp': 1600000000+i,
            'Label': np.where(label,'ERR','-'), 'EventTemplate': np.where(label,'error', np.char.add('event', (node*2+per_node%2).astype(str)))})
        source=d/'BGL.log_structured.csv'; raw.to_csv(source,index=False)
        pc=yaml.safe_load((base/'config/sourceorder_nodeaware_W120.yaml').read_text());pc['preprocessing'].update(window_size=4,stride=4)
        folder=d/'datasets/BGL/node'; p.prepare('BGL',pc,str(source),str(folder));p.audit_only('BGL',pc,str(folder))
        frames={k:pd.read_pickle(folder/f'{k}_df.pkl') for k in ['train','val','test']}
        assert [len(x) for x in frames.values()]==[1800,300,900]
        allrows=pd.concat(frames.values()); assert set(allrows.SourceRowId)==set(range(n));assert allrows.SourceRowId.is_unique
        train=frames['train']; assert train.groupby('Node_block_id').SequenceNode.nunique().max()==1
        assert train.groupby('Node_block_id').size().max()==4
        # Different nodes legitimately overlap in time.
        bounds=train.groupby('Node_block_id').EventOrder.agg(['min','max']).sort_values('min')
        assert (bounds['max'].iloc[:-1].to_numpy()>=bounds['min'].iloc[1:].to_numpy()).any()
        for col,val in [('SourceRowId',train.SourceRowId.iloc[1]),('SequenceNode','wrong'),('Node_block_id',train.Node_block_id.iloc[1])]:
            bad=train.copy();bad.loc[bad.index[0],col]=val
            try:audit_node_windows(bad,window_size=4)
            except ValueError:pass
            else:raise AssertionError(f'Undetected corruption {col}')
        cfg=yaml.safe_load((base/'config/chronological_v5_node_W120_C10.yaml').read_text());cfg['project']['root']=str(d);cfg['datasets']['root']=str(d/'datasets');cfg['runtime']['cpu_only']=True
        cfg['datasets']['entries']['BGL']['split_modes']['chronological'].update(folder='BGL/node',sequence_window_size=4)
        cfg['training'].update(epochs=1,patience=1,window_size=3,batch_size=32,embed_batch_size=16)
        cfg['model'].update(gru_hidden=8,template_embed_dim=4,time_embed_dim=4);cfg['controlled_drift']['min_normal_sequences']=8
        config=d/'config.yaml';config.write_text(yaml.safe_dump(cfg));m.apply_yaml_globals(cfg)
        args=m.config_to_args(cfg,'BGL',str(config),'chronological','A');args.v4_anomaly_only=True;args.v4_budget=50;args.v4_target_fpr=.05;args.v4_min_anom=1;args.v4_fpr_cap=.1;args.v4_blocks=3;args.v4_ks=(2,3,5);args.v4_projection_dim=8;args.v4_fit_cap=100
        m.validate_args(args);m.preflight_node_id_leakage_check(args);m.run(args)
        report=pd.read_csv(Path(args.output_root)/'shared/anomaly_detection_results_v5.csv');assert {'UNCOND_NC','NC'}<=set(report.protocol)
        pred=pd.read_csv(Path(args.output_root)/'shared/test_A_predictions_NC.csv');assert pred.end_order.is_monotonic_increasing;assert len(pred)==frames['test'].Node_block_id.nunique()
        args.sequence_strategy='global'
        try:m.preflight_node_id_leakage_check(args)
        except ValueError as e: assert 'overlapping fixed windows' in str(e)
        else:raise AssertionError('global audit unexpectedly accepted interleaved nodes')
    print('NODE-AWARE END-TO-END TEST PASSED')

if __name__=='__main__':run()
