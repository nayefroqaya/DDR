"""Strict node-local window audit; interleaving across nodes is legitimate."""
import numpy as np
import pandas as pd


def audit_node_windows(df, id_col='Node_block_id', window_size=120, node_col='Node'):
    if window_size <= 0:
        raise ValueError('window_size must be positive')
    required = [id_col, 'SequenceNode', 'SourceRowId', 'EventOrder', 'EventBinaryLabel', 'BinaryLabel']
    if any(c not in df for c in required) or df.empty or df[required].isna().any().any():
        raise ValueError('node-aware window audit: empty or missing required fields')
    if node_col not in df or df[node_col].isna().any() or not df[node_col].astype(str).eq(df.SequenceNode).all():
        raise ValueError('node-aware window audit: original node identifier mismatch')
    if df.SourceRowId.duplicated().any() or df.EventOrder.duplicated().any():
        raise ValueError('node-aware window audit: repeated raw event')
    if not df.EventBinaryLabel.isin([0, 1]).all() or not df.BinaryLabel.isin([0, 1]).all():
        raise ValueError('node-aware window audit: invalid binary labels')
    ordered = df.sort_values('EventOrder', kind='mergesort')
    group = ordered.groupby('SequenceNode', sort=False)
    expected = group.cumcount() // window_size
    check = pd.DataFrame({'node': ordered.SequenceNode, 'window': expected, 'seq': ordered[id_col]})
    if check.groupby(['node','window'], sort=False).seq.nunique().gt(1).any():
        raise ValueError('node-aware window audit: a node-local window is split')
    if check.groupby('seq', sort=False).node.nunique().gt(1).any() or check.groupby('seq', sort=False).window.nunique().gt(1).any():
        raise ValueError('node-aware window audit: mixed nodes or window boundaries')
    expected_label = ordered.groupby(id_col, sort=False).EventBinaryLabel.transform('max')
    if not np.array_equal(expected_label.to_numpy(), ordered.BinaryLabel.to_numpy()):
        raise ValueError('node-aware window audit: incorrect sequence labels')
    sizes = ordered.groupby(id_col, sort=False).size()
    if sizes.max() > window_size:
        raise ValueError('node-aware window audit: oversized sequence')
    return {'nodes': int(group.ngroups), 'sequences': int(len(sizes)), 'partial_windows': int((sizes < window_size).sum()), 'max_window_size': int(sizes.max()), 'passed': True}
