"""Evaluate binary sequence predictions against V2 shared scenario manifests.
No training of third-party baselines is performed by this script."""
import argparse
import json
from controlled_scenarios import NAMES, sha_file
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def evaluate(manifest, predictions):
    required={'Node_block_id','binary_label','scenario_position','scenario_label','drift_end_position'}
    if required-set(manifest): raise ValueError(f'Manifest missing {required-set(manifest)}')
    if {'Node_block_id','binary_prediction'}-set(predictions): raise ValueError('Predictions require Node_block_id,binary_prediction')
    for df in (manifest,predictions):
        if df.Node_block_id.isna().any() or df.Node_block_id.duplicated().any(): raise ValueError('Exactly one non-null row per Node_block_id required')
    if set(manifest.Node_block_id)!=set(predictions.Node_block_id): raise ValueError('Prediction IDs differ from manifest IDs')
    if not predictions.binary_prediction.isin([0,1]).all(): raise ValueError('binary_prediction must be 0 or 1')
    df=manifest.merge(predictions[['Node_block_id','binary_prediction']],on='Node_block_id',validate='one_to_one')
    p,r,f,n=precision_recall_fscore_support(df.binary_label,df.binary_prediction,labels=[0,1],zero_division=0)
    out={'anomaly_precision':p[1],'anomaly_recall':r[1],'anomaly_f1':f[1],'class0_precision':p[0],'class0_recall':r[0],'class0_f1':f[0]}
    gt=df[df.scenario_label=='DRIFT']
    if len(gt):
        post=df[(df.scenario_position>int(df.drift_end_position.iloc[0])) & (df.binary_label==0)]
        out['post_change_false_anomaly_rate']=float(post.binary_prediction.mean()) if len(post) else None
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario-dir',required=True,type=Path)
    p.add_argument('--method',required=True)
    p.add_argument('--pred-a',required=True,type=Path);p.add_argument('--pred-b',required=True,type=Path);p.add_argument('--pred-c',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();rows=[]
    report=json.loads((a.scenario_dir/'scenario_export_summary.json').read_text())
    for k,name in NAMES.items():
        for file,field in [(name+'.pkl','dataset_sha256'),('manifest_'+k+'.csv','manifest_sha256')]:
            if sha_file(a.scenario_dir/file)!=report['files'][k][field]:
                raise ValueError(f'Frozen benchmark checksum mismatch: {file}')
    for k,path in [('A',a.pred_a),('B',a.pred_b),('C',a.pred_c)]:
        m=pd.read_csv(a.scenario_dir/f'manifest_{k}.csv',dtype={'Node_block_id':str}); pred=pd.read_csv(path,dtype={'Node_block_id':str})
        rows.append({'method':a.method,'scenario':k,**evaluate(m,pred)})
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False);print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
