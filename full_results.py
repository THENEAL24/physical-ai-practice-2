"""Validate the five full runs and export CSVs without touching the pilot study."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

from experiment import PLAN, REV, parse_eval
from quick import export, parse_curve

DEFAULT_SCALES = dict(box_target=8., gripper_box=4., no_floor_collision=.25,
                      robot_target_qpos=.3)


def check(condition, name, reason):
    if not condition:
        raise ValueError(f"{name}: {reason}")


def validate_run(root, name, settings):
    change, n = settings
    folder = root / 'results' / name
    work = root / 'work'
    logs = work / 'logs' / name
    def read(path):
        return json.loads(path.read_text())
    row = read(folder / 'data.json')
    config = read(folder / 'ppo.json')
    scales = DEFAULT_SCALES.copy()
    if change:
        key, value = change.split(' = ')
        scales[key.split('.')[-1]] = float(value)
    model = f'model_{n-1}.pt'
    check(row['source'] == REV and row['name'] == name and row['change'] == change
          and row['iterations'] == n, name, 'unexpected plan or revision')
    check(row['scales'] == scales == read(logs / 'scales.json'), name, 'reward weights')
    check(config == read(logs / 'config.json') and config['seed'] == 1
          and config['num_steps_per_env'] == 40 and config['max_iterations'] == n
          and config['algorithm']['learning_rate'] == row['learning_rate'] == .001,
          name, 'PPO configuration')
    check(row['checkpoint'] == model and (logs / model).stat().st_size > 0,
          name, 'missing or wrong checkpoint')
    train = (work / f'{name}.log').read_text()
    evaluation = (work / f'{name}.eval.log').read_text()
    check(f'Загрузка чекпоинта: logs/{name}/{model}' in evaluation, name, 'evaluation model')
    resumed = row.get('resumed_from')
    if resumed is not None:
        duration_ok = (0 <= resumed < n-1 and
                       row['seconds'] == row['prefix_seconds'] + row['resume_seconds'] and
                       f"Продолжение с итерации {resumed+1}" in train and
                       f"Обучение завершено за {row['resume_seconds']} с" in train and
                       f"--resume logs/{name}/model_{resumed}.pt" in row['resume_command'])
    else:
        duration_ok = f"Обучение завершено за {row['seconds']} с" in train
    check(re.search(r'Параллельных сред:\s*4096\b', train)
          and duration_ok and row['seconds'] > 0, name, 'training log')
    eps = parse_eval(evaluation)
    check(eps == row['episodes'], name, 'episode log')
    for ep in eps:
        dist = ep['distance_m']
        # The course log rounds to one millimetre. At exactly 0.050 use its flag.
        check(math.isfinite(ep['reward']) and math.isfinite(dist)
              and (dist == .05 or ep['success'] == (dist < .05)), name, 'invalid episode')
    with (folder / 'curve.csv').open() as f:
        curve = [(int(r['iteration']), float(r['mean_reward'])) for r in csv.DictReader(f)]
    recorded = parse_curve(train)
    # The console rounds to two decimals; TensorBoard stores scalar values as float32.
    steps = [i for i, _ in curve]
    if resumed is None:
        contiguous = bool(steps) and steps == list(range(steps[0], n))
    else:
        prefix = [i for i in steps if i<=resumed]
        suffix = [i for i in steps if i>resumed]
        # After simulator reset there may be no completed episodes for the first
        # 3 updates (150 steps/episode, 40 steps/update). No reward is fabricated.
        contiguous = (prefix and suffix and prefix[-1]==resumed and
                      prefix==list(range(prefix[0],resumed+1)) and
                      resumed+1<=suffix[0]<=resumed+4 and
                      suffix==list(range(suffix[0],n)) and
                      steps==prefix+suffix and recorded[resumed][1]==row['prefix_seconds'])
    check(curve and curve[-1] == (n-1, row['mean_reward']) and contiguous and
          all(i in recorded and math.isfinite(v) and
              abs(recorded[i][0]-v) <= .005 + abs(v)*2**-24 + 1e-8
              for i, v in curve),
          name, 'reward curve differs from training log')
    row.update(curve=curve, successes=sum(e['success'] for e in eps),
               lifts=sum(e['grasp'] for e in eps),
               median_cm=round(median(e['distance_m'] for e in eps)*100, 2))
    return row


def compile_runs(root):
    runs = [validate_run(root, name, spec) for name, spec in PLAN.items()]
    for row in runs:
        row['delta_pp'] = 10*(row['successes']-runs[0]['successes'])
        row['delta_reward'] = round(row['mean_reward']-runs[0]['mean_reward'], 2)
    return runs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    export(compile_runs(args.root), args.root / 'results')
