"""The main results table and the figure script, from the saved results in results/."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from evaluate import read_episodes, t1_table  # noqa: E402

# T1 of the thesis: (model, suite, arm) -> successes per seed 17/18/19.
T1 = {
    ('SmolVLA', 'nominal', 'Base'): (5, 6, 7), ('SmolVLA', 'nominal', 'Aug'): (11, 12, 11),
    ('SmolVLA', 'nominal', 'Aug-mismatched'): (7, 7, 6), ('SmolVLA', 'nominal', 'Raw'): (6, 8, 9),
    ('BC', 'nominal', 'Base'): (6, 6, 6), ('BC', 'nominal', 'Aug'): (12, 12, 12),
    ('BC', 'nominal', 'Aug-mismatched'): (5, 7, 6), ('BC', 'perturbation', 'Base'): (7, 4, 4),
    ('BC', 'perturbation', 'Aug'): (16, 14, 15), ('BC', 'perturbation', 'Aug-mismatched'): (3, 7, 6),
}


class ResultsTests(unittest.TestCase):
    def test_saved_episodes_reproduce_t1(self):
        table = t1_table(read_episodes([ROOT/'results/t1_episodes.csv']))
        self.assertEqual(set(table), set(T1))
        for key, successes in T1.items():
            trials = 16 if key[1] == 'perturbation' else 12
            self.assertEqual([table[key][s] for s in ('17', '18', '19')], [[k, trials] for k in successes], key)
            self.assertEqual(table[key]['all'], [sum(successes), 3*trials], key)

    def test_figure_script_writes_the_three_figures(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT/'scripts/make_figures.py'), '--out', out], check=True,
                           capture_output=True, env={'MPLCONFIGDIR': out, 'PATH': ''})
            names = sorted(p.name for p in Path(out).glob('fig_*'))
        self.assertEqual(names, [f'{n}.{e}' for n in ('fig_h1', 'fig_h2_forest', 'fig_scaling') for e in ('pdf', 'png')])


if __name__ == '__main__':
    unittest.main()
