"""Small synthetic fixtures for the full-series integrity checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment import PLAN, REV, parse_eval
from full_results import DEFAULT_SCALES, compile_runs


class FullResults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for i, (name, (change, n)) in enumerate(PLAN.items()):
            out = self.root / 'results' / name
            logs = self.root / 'work' / 'logs' / name
            for folder in (out, logs):
                folder.mkdir(parents=True)
            model = f'model_{n-1}.pt'
            (logs / model).write_bytes(b'test')
            config = json.dumps(dict(seed=1, max_iterations=n, num_steps_per_env=40,
                                     algorithm=dict(learning_rate=.001)))
            (logs / 'config.json').write_text(config)
            (logs / 'finished.json').write_text(json.dumps(dict(seconds=10,change=change,iterations=n)))
            (out / 'ppo.json').write_text(config)
            scales = DEFAULT_SCALES.copy()
            if change:
                field, weight = change.split(' = ')
                scales[field.split('.')[-1]] = float(weight)
            (logs / 'scales.json').write_text(json.dumps(scales))
            (out / 'curve.csv').write_text(f'iteration,mean_reward\n{n-1},{i}.0\n')
            (self.root / 'work' / f'{name}.log').write_text(
                f'Параллельных сред: 4096\nLearning iteration {n-1}/{n}\n'
                f'Mean reward: {i}.00\nTime elapsed: 0:00:10\nОбучение завершено за 10 с')
            text = f'Загрузка чекпоинта: logs/{name}/{model}\n'
            for j in range(1,11):
                mark, dist = ('✔','.02') if j <= i else ('✘','.09')
                text += (f'Эпизод {j}/10: reward = 3.5, захват: ✔, успех: {mark} '
                         f'(расстояние до цели = {dist} м)\n')
            text += f'Итого: захватов 10/10, success rate = {i}/10, средняя награда 3.5'
            (self.root / 'work' / f'{name}.eval.log').write_text(text)
            (out / 'data.json').write_text(json.dumps(dict(
                name=name, source=REV, iterations=n, checkpoint=model, change=change,
                scales=scales, learning_rate=.001, mean_reward=i, episodes=parse_eval(text),
                seconds=10, command=f'python3 train.py --exp_name {name}',
                infer=f'python3 inference.py --checkpoint logs/{name}/{model} --episodes 10')))

    def test_metrics(self):
        rows = compile_runs(self.root)
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(len(r['episodes']) for r in rows), 50)
        self.assertEqual(rows[1]['checkpoint'], 'model_499.pt')
        self.assertEqual(rows[-1]['delta_pp'], 40)
        self.assertEqual(rows[-1]['delta_reward'], 4)

    def test_build_submission_uses_verified_data(self):
        from build_submission import build
        repo = self.root / 'repo'
        repo.mkdir()
        for file in ('README.md','metrics.csv','episodes.csv','curves.csv','training.png'):
            (repo / file).write_text('pilot data')
        out = self.root / 'submission'
        with patch('build_submission.plot'):
            build(self.root, out, repo)
        self.assertIn('Полная серия', (out / 'README.md').read_text())
        self.assertEqual((out / 'pilot/README.md').read_text(), 'pilot data')
        self.assertEqual(len(list((out / 'evidence').iterdir())), 5)

    def test_resumed_curve_gap(self):
        data = self.root / 'results/baseline/data.json'
        row = json.loads(data.read_text())
        row.update(resumed_from=995, prefix_seconds=10, resume_seconds=20, seconds=30,
                   resume_command='python3 train_resume.py --resume logs/baseline/model_995.pt')
        data.write_text(json.dumps(row))
        data.with_name('curve.csv').write_text('iteration,mean_reward\n995,0.0\n999,0.0\n1000,0.0\n')
        log = self.root / 'work/baseline.log'
        log.write_text('Параллельных сред: 4096\nLearning iteration 995/1001\nMean reward: 0.00\nTime elapsed: 0:00:10\n'
                       'Продолжение с итерации 996\nLearning iteration 999/1001\nMean reward: 0.00\nTime elapsed: 0:00:15\n'
                       'Learning iteration 1000/1001\nMean reward: 0.00\nTime elapsed: 0:00:20\nОбучение завершено за 20 с')
        self.assertEqual(compile_runs(self.root)[0]['seconds'],30)

    def test_resume_patch(self):
        from resume_full import patch_resume, truncate_log
        source = '        runner.load(args.resume, map_location=device)\n        num_learning_iterations=args.max_iters,\n'
        patched = patch_resume(source)
        self.assertIn('runner.current_learning_iteration += 1',patched)
        self.assertIn('num_learning_iterations=args.max_iters - runner.current_learning_iteration,',patched)
        self.assertEqual(truncate_log('Learning iteration 1/5\na\nLearning iteration 2/5\nb\n', 1), 'Learning iteration 1/5\na\n')

    def test_rounding_float32(self):
        path = self.root / 'results/baseline/curve.csv'
        path.write_text('iteration,mean_reward\n1000,1269.574951171875\n')
        data = path.with_name('data.json')
        row = json.loads(data.read_text())
        row['mean_reward'] = 1269.574951171875
        data.write_text(json.dumps(row))
        log = self.root / 'work/baseline.log'
        log.write_text(log.read_text().replace('Mean reward: 0.00','Mean reward: 1269.58'))
        self.assertAlmostEqual(compile_runs(self.root)[0]['mean_reward'],1269.574951171875)

    def test_reject_early_checkpoint(self):
        path = self.root / 'work' / 'baseline.eval.log'
        path.write_text(path.read_text().replace('model_1000.pt','model_600.pt'))
        with self.assertRaisesRegex(ValueError, 'evaluation model'):
            compile_runs(self.root)

    def test_reject_tampered_curve(self):
        (self.root / 'results/baseline/curve.csv').write_text('iteration,mean_reward\n1000,10\n')
        with self.assertRaisesRegex(ValueError, 'reward curve'):
            compile_runs(self.root)

    def test_reject_missing_experiment(self):
        (self.root / 'results/box_target_half/data.json').unlink()
        with self.assertRaises(FileNotFoundError):
            compile_runs(self.root)
