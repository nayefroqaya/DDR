"""Independent checks of the V2 controlled benchmark. No encoder needed."""
from pathlib import Path
import sys, tempfile
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from controlled_scenarios import build_event_scenarios, export_frozen, NAMES


def fixture(shared=False):
    rows=[]
    for i in range(100):
        for j in range(3):
            o=i*3+j;t=f'Template {j}'
            rows.append(dict(Node_block_id=f'b{i}',EventOrder=o,SourceRowId=o,_ParsedTimestamp=pd.Timestamp('2020-01-01',tz='UTC')+pd.Timedelta(seconds=o),BinaryLabel=int(i%11==0),EventTemplate=t,Content=f'Text {j}',EventId=f'id{j}'))
    f=pd.DataFrame(rows)
    if shared:
        # Same raw event belongs to a second HDFS block; it must not be changed.
        duplicate=f.iloc[[140]].copy();duplicate.Node_block_id='b45';duplicate.BinaryLabel=0
        f=pd.concat([f,duplicate],ignore_index=True).sort_values(['EventOrder','SourceRowId'],kind='mergesort').reset_index(drop=True)
    return f


def run():
    for shared in (False,True):
        src=fixture(shared)
        opts=dict(seed=42,sudden_drift_label_window=20,gradual_low=.3,gradual_high=.8,min_normal_sequences=20,prefix='Service activity: ')
        frames,manifests,meta=build_event_scenarios(src,'Node_block_id','EventTemplate','_ParsedTimestamp','BinaryLabel',**opts)
        pd.testing.assert_frame_equal(frames['A'],src)
        invariant=['Node_block_id','EventOrder','SourceRowId','_ParsedTimestamp','BinaryLabel']
        masks={k:frames[k].EventTemplate.ne(src.EventTemplate) for k in ('A','B','C')}
        assert not masks['A'].any() and masks['B'].any() and masks['C'].any()
        assert not (masks['C'] & ~masks['B']).any()
        for k,f in frames.items():
            pd.testing.assert_frame_equal(f[invariant],src[invariant])
            pd.testing.assert_frame_equal(f.loc[src.BinaryLabel==1],src.loc[src.BinaryLabel==1],check_dtype=False)
            assert not (masks[k] & src.SourceRowId.duplicated(keep=False)).any()
            assert manifests[k].Node_block_id.tolist()==manifests['A'].Node_block_id.tolist()
            assert manifests[k].modified_events.sum()==masks[k].sum()
            if k!='A': assert (src.loc[masks[k],'EventOrder']>meta['scenarios'][k]['boundary_event_order']).all()
        for k in ('B','C'):
            end=meta['scenarios'][k]['drift_end_position'];assert manifests[k].loc[manifests[k].scenario_position>end,'modified_events'].sum()>0
        # All eligible events in the final C regime are identical to B.
        final_ids=set(manifests['C'].loc[manifests['C'].scheduled_probability==1,'Node_block_id'])
        pd.testing.assert_frame_equal(frames['B'].loc[src.Node_block_id.isin(final_ids)],frames['C'].loc[src.Node_block_id.isin(final_ids)])
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'scenarios';export_frozen(frames,manifests,meta,out)
            export_frozen(frames,manifests,meta,out)  # exact repeat allowed
            for k,name in NAMES.items(): pd.testing.assert_frame_equal(pd.read_pickle(out/(name+'.pkl')),frames[k])
            with open(out/'manifest_B.csv','a') as f:f.write('corrupt\n')
            try:export_frozen(frames,manifests,meta,out)
            except ValueError:pass
            else:raise AssertionError('Expected corrupt frozen manifest rejection')
    print('SCENARIO TEST PASSED: order, source IDs, labels, shared events, post-change regime, frozen reuse, corruption rejection')

if __name__=='__main__':run()
