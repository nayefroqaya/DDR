import json
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import prepare_sourceorder_from_drain as prep


class HDFSTimestampTest(unittest.TestCase):
    def test_complete_block_exclusion_and_shared_source_event(self):
        raw = pd.DataFrame({'SourceRowId': [0, 1, 2, 3], '_ParsedTimestamp': pd.to_datetime([None, '2020-01-01', '2020-01-02', None], utc=True)})
        work = raw.iloc[[0, 0, 1, 1, 2]].copy().reset_index(drop=True)
        work['Node_block_id'] = ['A', 'B', 'A', 'C', 'C']
        work['_SequenceBinaryLabel'] = [0, 1, 0, 0, 0]
        work['EventOrder'] = work['SourceRowId']
        retained, manifest, audit = prep.exclude_hdfs_missing_timestamp_blocks(work, raw)
        self.assertEqual(set(retained.Node_block_id), {'C'})
        self.assertEqual(retained.SourceRowId.tolist(), [1, 2])
        self.assertEqual(set(manifest.Node_block_id), {'A', 'B'})
        self.assertEqual(audit['excluded_normal_sequences'], 1)
        self.assertEqual(audit['excluded_anomaly_sequences'], 1)
        self.assertEqual(audit['raw_source_events_missing_or_unparsed_timestamp'], 2)
        self.assertEqual(audit['missing_timestamp_source_events_without_block_id'], 1)
        self.assertEqual(audit['excluded_block_event_rows'], 3)
        self.assertEqual(audit['retained_missing_timestamps'], 0)
        self.assertTrue(audit['all_sequences_accounted_for'])

    def test_no_valid_timestamp_rejected(self):
        raw = pd.DataFrame({'SourceRowId': [0], '_ParsedTimestamp': [pd.NaT]})
        with self.assertRaises(ValueError):
            prep.exclude_hdfs_missing_timestamp_blocks(raw, raw)

    def test_end_to_end_and_saved_audit(self):
        cfg = prep.load_cfg(str(Path(__file__).resolve().parents[1] / 'config/sourceorder_from_drain.yaml'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(120):
                for j in range(2):
                    rows.append({'Timestamp': None if i in (0, 1) and j == 0 else str(pd.Timestamp('2020-01-01') + pd.Timedelta(seconds=2*i+j)), 'BlockId': f'blk_{i}', 'EventTemplate': 'template'})
            source = root / 'HDFS.log_structured.csv'
            pd.DataFrame(rows).to_csv(source, index=False)
            pd.DataFrame({'BlockId': [f'blk_{i}' for i in range(120)], 'Label': ['Anomaly' if i == 1 else 'Normal' for i in range(120)]}).to_csv(root / 'anomaly_label.csv', index=False)
            output = root / 'out'
            prep.prepare('HDFS', cfg, str(source), str(output))
            prep.audit_only('HDFS', cfg, str(output))
            audit = json.loads((output / 'chronological_split_audit.json').read_text())
            counts = audit['source']['hdfs_timestamp_exclusion']
            self.assertEqual(counts['excluded_sequences'], 2)
            self.assertEqual(counts['excluded_normal_sequences'], 1)
            self.assertEqual(counts['excluded_anomaly_sequences'], 1)
            self.assertEqual(counts['retained_block_event_rows'], 236)
            self.assertTrue(audit['integrity']['required_fields']['passed'])
            for split in ['train','val','test']:
                df = pd.read_pickle(output / f'{split}_df.pkl')
                self.assertFalse(df.Node_block_id.isin(['blk_0','blk_1']).any())
                self.assertTrue(df._ParsedTimestamp.notna().all())
                self.assertTrue(df.groupby('Node_block_id').size().eq(2).all())
            df.loc[df.index[0], '_ParsedTimestamp'] = pd.NaT
            df.to_pickle(output / 'test_df.pkl')
            with self.assertRaisesRegex(RuntimeError, 'Required fields audit failed'):
                prep.audit_only('HDFS', cfg, str(output))

if __name__ == '__main__':
    unittest.main()
