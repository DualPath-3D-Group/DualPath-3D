"""E6 contracts without patient data or model checkpoints."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dualpath3d.fusion import chain, graphcut, taxonomy


class E6Tests(unittest.TestCase):
    def test_all_fdi_and_background_roundtrips(self):
        for jaw, teeth in chain.FDI_BY_JAW.items():
            labels = np.array([0] + teeth, dtype=np.int32)
            local = chain.fdi_to_local(labels, jaw)
            np.testing.assert_array_equal(chain.local_to_fdi(local, jaw), labels)
            columns = chain.fdi_to_index(labels)
            np.testing.assert_array_equal(chain.index_to_fdi(columns, jaw), labels)
            np.testing.assert_array_equal(taxonomy.fdi_of_index(columns, jaw)[1:], labels[1:])

    def test_lower_quadrants_and_invalid_columns(self):
        self.assertEqual(taxonomy.tooth_index(37), 15)
        self.assertEqual(taxonomy.tooth_index(47), 7)
        self.assertEqual(taxonomy.fdi_of_index(15, 'lower'), 37)
        self.assertEqual(taxonomy.fdi_of_index(7, 'lower'), 47)
        for indices, jaw in (([-1], 'lower'), ([33], 'upper'), ([17], 'lower'), ([1], 'invalid')):
            with self.assertRaises(ValueError):
                chain.index_to_fdi(np.array(indices), jaw)
        for fdi in (10, 19, 29, 39, 49, 55):
            with self.assertRaises(ValueError):
                taxonomy.tooth_index(fdi)

    def test_probability_route_restores_mrf_and_keeps_pre_route_statistics(self):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces, labels = np.array([[0, 1, 2]]), np.array([11, 11, 12])
        prob = np.zeros((3, 33), dtype=np.float32)
        prob[:, 1], prob[:, 2] = 0.8, 0.2
        cfg = chain.default_cut_config()
        cfg.passes, cfg.post_lcc = 1, False
        def candidate(p, initial, *args, **kwargs):
            result = initial.copy()
            result[0] = 2
            return result, {'energy_before': 1.0, 'energy_after': .9}
        # Substitute optimizer only; real mesh/band/geometry and routing execute.
        with patch.object(chain, 'run_cut', side_effect=candidate):
            routed = chain.apply_chain(verts, faces, prob, labels, 'upper', cfg, route_tau=.84)
            plain = chain.apply_chain(verts, faces, prob, labels, 'upper', cfg)
        self.assertTrue(routed.routed_back)
        self.assertEqual(routed.bad_ratio, 1.0)
        np.testing.assert_array_equal(routed.labels, labels)
        self.assertGreater(routed.changed_ratio, 0.0)
        self.assertEqual(routed.violations, 0)
        self.assertFalse(plain.routed_back)
        self.assertEqual(plain.labels[0], 12)

    @unittest.skipIf(graphcut.maxflow is None, 'PyMaxflow unavailable; real optimizer not exercised')
    def test_real_cut_fixed_vertices_and_energy(self):
        p = np.array([[.99, .01], [.01, .99], [.01, .99], [.01, .99]])
        initial, free = np.zeros(4, dtype=np.int32), np.array([False, True, True, False])
        r, c, w = np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([.1, .1, .1])
        result, stats = graphcut.run_cut(p, initial, r, c, w, free, candidates=[0, 1])
        np.testing.assert_array_equal(result[~free], initial[~free])
        self.assertLessEqual(stats['energy_after'], stats['energy_before'] + 1e-9)
        self.assertTrue(np.any(result[free] != initial[free]))

    def test_json_csv_cases_and_aggregates(self):
        for stem in ('metrics_mrf_baseline', 'metrics_chain_cut'):
            d = json.loads((ROOT / 'results/final' / (stem + '.json')).read_text(encoding='utf-8'))
            s, rows = d['summary'], d['per_case']
            with (ROOT / 'results/final' / (stem + '_per_case.csv')).open(encoding='utf-8', newline='') as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertEqual(len({r['pid'] for r in rows}), 24)
            self.assertEqual([r['pid'] for r in rows], [r['pid'] for r in csv_rows])
            for key in ('dice_macro', 'dice_micro', 'hd95_mm', 'band_ratio', 'changed_ratio'):
                self.assertAlmostEqual(sum(r[key] for r in rows) / len(rows), s[key], delta=6e-7)
            for key in ('n_gt_teeth', 'n_hit', 'violations'):
                self.assertEqual(sum(r[key] for r in rows), s[key])
            self.assertEqual(s['n_gt_teeth'], 311)
            self.assertEqual(s['violations'], 0)
            self.assertEqual(sum(r['routed_back'] for r in rows), s['routed_cases'])
            for a, b in zip(rows, csv_rows):
                for key in a:
                    if key != 'pid':
                        self.assertAlmostEqual(float(a[key]), float(b[key]), places=9)

    def test_recorded_tradeoff(self):
        def summary(name):
            return json.loads((ROOT / 'results/final' / name).read_text(encoding='utf-8'))['summary']
        a, b = summary('metrics_mrf_baseline.json'), summary('metrics_chain_cut.json')
        self.assertGreater(b['dice_macro'], a['dice_macro'])
        self.assertLess(b['dice_micro'], a['dice_micro'])
        self.assertLess(b['hd95_mm'], a['hd95_mm'])
        self.assertEqual(b['n_hit'] - a['n_hit'], 1)
        self.assertEqual(b['routed_cases'], 12)


if __name__ == '__main__':
    unittest.main()
