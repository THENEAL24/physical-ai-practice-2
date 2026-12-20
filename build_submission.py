"""Prepare a full submission in a staging directory only after all five runs validate."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

from experiment import PLAN, REV
from full_results import compile_runs
from quick import export
from plot_results import plot

LABELS = {'baseline': 'Контроль', 'max_iters_500': '500 итераций',
          'box_target_strong': 'Близость к цели ×5', 'qpos_strong': 'Поза руки ×100',
          'box_target_half': 'Близость к цели ×0,5'}


def duration(s):
    m, s = divmod(s, 60)
    return f'{m} мин {s:02d} с'


def render(runs, out):
    b, short, target, qpos, half = runs
    lines = ['# PandaPickCube · Практика 2', '',
             '**Архитектура решений / Physical AI** · MuJoCo Playground, PPO, RSL-RL', '',
             'Полная серия: пять независимых обучений на 1001 / 500 / 1001 / 1001 / 1001 обновлениях PPO и 50 контрольных эпизодов.', '',
             '[Метрики и команды](metrics.csv) · [Все эпизоды](episodes.csv) · [Кривые по итерациям](curves.csv) · [Пилотная серия (ZIP)](pilot.zip) · [Доказательства по опытам (ZIP)](evidence.zip) · [Блокнот Colab](https://colab.research.google.com/github/THENEAL24/physical-ai-practice-2/blob/main/Practice_2.ipynb)', '',
             '## Результаты', '',
             'Успех — в конце эпизода куб находится строго ближе 5 см к цели. SR — доля успешных эпизодов. Подъём выше 20 см учитывается отдельно. Изменения рассчитаны относительно полного контроля.', '',
             '| Опыт | Обновления | mean_reward | Δ награды | SR | Δ SR, п.п. | Время | Подъёмы | Медиана ошибки, см |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        d = '—' if r is b else f"{r['delta_reward']:+.2f}"
        h = '—' if r is b else f"{r['delta_pp']:+d}"
        lines.append(f"| {LABELS[r['name']]} | {r['iterations']} | {r['mean_reward']:.2f} | {d} | {r['successes']}/10 | {h} | {duration(r['seconds'])} | {r['lifts']}/10 | {r['median_cm']:.2f} |")
    lines += ['', '![Кривые обучения](training.png)', '',
              'Тонкая линия — исходные значения, толстая — скользящее среднее за 10 обновлений. Справа над каждой панелью показана последняя несглаженная награда. Шкалы панелей различаются.', '',
              '## Сравнение', '',
              f"При ограничении обучения до 500 обновлений время составило {short['seconds']/b['seconds']:.1%} от контроля. Награда изменилась на {short['delta_reward']:+.2f}, SR — на {short['delta_pp']:+d} п.п. Здесь функция награды одинакова, поэтому значения mean_reward сопоставимы напрямую.", '',
              f"При увеличении box_target с 8 до 40 получено {target['successes']}/10 успешных эпизодов; при увеличении robot_target_qpos с 0.3 до 30 — {qpos['successes']}/10. Изменение весов меняет шкалу награды. SR и расстояние до цели вычисляются одинаково для всех политик, поэтому по ним оцениваем перенос куба.", '',
              f"**Масштаб.** При тех же весах и вдвое меньшем числе обновлений агент поднимал куб в {short['lifts']}/10 эпизодов, но ни разу не завершил перенос. Это согласуется с недостаточным объёмом опыта для освоения второй фазы задачи.", '',
              f"**Опыт A — усиление основной компоненты.** Ожидалось, что увеличенный вес близости к цели поможет переносу. Получено {target['lifts']}/10 подъёмов и SR {target['successes']}/10. Значит, в этом запуске увеличение веса не помогло освоить даже подъём. Возможное объяснение: изменение относительных стимулов затруднило поиск стратегии, включающей подход, захват и перенос; точный механизм по этим логам не доказан.", '',
              f"**Опыт B — усиление вспомогательной компоненты.** Награда выросла до {qpos['mean_reward']:.2f} при SR {qpos['successes']}/10 и отсутствии подъёмов. Это соответствует гипотезе о доминировании поощрения близости к исходной позе: PPO максимизирует заданную награду, а не семантическую цель доставки куба. Высокая награда здесь не означает высокое качество решения задачи.", '']
    main_variants = runs[1:4]
    for key, title in [('delta_reward','абсолютное изменение награды'), ('delta_pp','абсолютное изменение SR')]:
        highest = max(abs(r[key]) for r in main_variants)
        names = ', '.join(LABELS[r['name']] for r in main_variants if abs(r[key]) == highest)
        lines.append(f'Наибольшее {title} среди трёх заданных изменений: {names}.')
    lines += ['', '### Наблюдения за поведением', '']
    for r in runs:
        fail_after_lift = sum(ep['grasp'] and not ep['success'] for ep in r['episodes'])
        miss = [str(ep['seed'] - 41) for ep in r['episodes'] if not ep['success']]
        detail = f" Неуспешные эпизоды: {', '.join(miss)}." if miss else ' Все десять переносов успешны.'
        lines.append(f"- **{LABELS[r['name']]}:** подъём в {r['lifts']}/10, подъём без конечного попадания в цель в {fail_after_lift}/10, медианная конечная ошибка {r['median_cm']:.2f} см.{detail}")
    lines += ['', 'Наблюдения выше основаны на числовых логах rollouts; подъём не обязательно означает устойчивый захват. Один успех меняет оценку SR на 10 п.п.', '',
              '## Самостоятельный эксперимент', '',
              '**Гипотеза до запуска.** При уменьшении `box_target` с 8 до 4 ожидаю снижения финальной награды и хотя бы на один успешный перенос меньше относительно контроля. При одинаковой траектории уменьшается вклад близости к цели, тогда как поощрение за приближение захвата к кубу сохраняется.', '',
              f"**Результат.** Награда изменилась на {half['delta_reward']:+.2f}, SR — на {half['delta_pp']:+d} п.п. Прогноз по награде {'подтвердился' if half['delta_reward'] < 0 else 'не подтвердился'}, по SR {'подтвердился' if half['delta_pp'] < 0 else 'не подтвердился'}. Изменения согласуются с различием в функции награды и выученных траекториях. Один seed обучения не позволяет установить устойчивость эффекта. Для дальнейшей проверки нужны несколько независимых обучений при одинаковых условиях.", '',
              '## Карта параметров', '',
              '| Параметр | Файл или способ доступа | Ключ или флаг | Значение по умолчанию |',
              '|---|---|---|---|',
              '| num_envs | train.py → device_utils.default_num_envs | `--num_envs` | 4096 на CUDA, 64 на CPU/MPS |',
              '| learning_rate | config.py → build_runner_cfg → manipulation_params.rsl_rl_config | `cfg_dict["algorithm"]["learning_rate"]` | 0.001 (начальное, адаптивное расписание) |',
              '| max_iters | train.py → parse_args | `--max_iters` | 1001, нумерация с 0 |',
              '| gripper_box | registry.get_default_config → PandaPickCube | `env_cfg.reward_config.scales.gripper_box` | 4.0 |', '',
              '## Условия и воспроизводимость', '',
              'Tesla T4, 4096 параллельных сред, 40 шагов на среду за обновление, seed обучения 1. При инференсе все модели проверены на одинаковых сценах с seed от 42 до 51 и стандартными весами награды. `mean_reward` — последнее несглаженное значение `Train/mean_reward` из TensorBoard; время — измеренное время `runner.learn`, включая первую компиляцию JAX и без инференса.', '',
              f'Исходный проект Практикума: [ревизия {REV[:7]}](https://sourcecraft.dev/practicum/ap-physicalai-1/commit/{REV}). Версии пакетов в [requirements.txt](requirements.txt).', '',
              '| Политика | Изменение кода до создания среды | Команда обучения | Чекпоинт |',
              '|---|---|---|---|']
    for r in runs:
        change = f"`{r['change']}`" if r['change'] else '—'
        lines.append(f"| {LABELS[r['name']]} | {change} | `{r['command']}` | `{r['checkpoint']}` |")
    for r in runs:
        if 'resumed_from' in r:
            lines += ['', f"{LABELS[r['name']]}: обучение возобновлено после сохранённого обновления {r['resumed_from']+1} (`{r['resume_command']}`). Восстановлены веса актора, критика и состояние оптимизатора; состояние среды и RNG инициализированы заново. Время оценено как сумма зафиксированного времени префикса и времени продолжения. Кривая показывает только реально записанные значения, поэтому в месте перезапуска возможен пропуск первых обновлений без завершённого эпизода."]
    lines += ['', 'Команды проверки приведены в `infer` в [metrics.csv](metrics.csv). Конфигурации PPO, веса среды и журналы инференса доступны в [evidence.zip](evidence.zip), разложены по пяти папкам с именами экспериментов.', '',
              '### Как повторить', '',
              '[Открыть Practice_2.ipynb в Google Colab](https://colab.research.google.com/github/THENEAL24/physical-ai-practice-2/blob/main/Practice_2.ipynb). Выберите GPU и выполните ячейки по порядку. Повторный запуск в той же среде пропускает уже обработанные опыты.', '',
              '```bash', 'python3 -m pip install -r requirements.txt', 'python3 -m unittest -v', 'python3 experiment.py', 'python3 full_results.py', '```', '',
              'Выполнение занимает несколько часов. Новые результаты сохраняются в `results/`, журналы и модели — в `work/`. `python3 plot_results.py` строит график из опубликованных CSV. Проверка полного набора результатов перед публикацией выполняется командой `python3 full_results.py`.', '']
    (out / 'README.md').write_text('\n'.join(lines))


def build(root, out, repo):
    runs = compile_runs(root)  # Reject incomplete or contradictory results before writing.
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Staging directory is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    pilot = out / 'pilot'
    pilot.mkdir()
    pilot_files = ['README.md', 'metrics.csv', 'episodes.csv', 'curves.csv', 'training.png']
    if (repo / 'pilot.zip').is_file():
        with zipfile.ZipFile(repo / 'pilot.zip') as z:
            for filename in pilot_files:
                (pilot / filename).write_bytes(z.read('pilot/' + filename))
    else:
        pilot_source = repo / 'pilot' if (repo / 'pilot').is_dir() else repo
        for filename in pilot_files:
            shutil.copy2(pilot_source / filename, pilot / filename)
    export(runs, out)
    plot(out)
    for r in runs:
        name = r['name']
        d = out / 'evidence' / name
        d.mkdir(parents=True)
        for f in ['data.json', 'ppo.json', 'curve.csv']:
            shutil.copy2(root / 'results' / name / f, d / f)
        for f in ['scales.json', 'finished.json']:
            shutil.copy2(root / 'work' / 'logs' / name / f, d / f)
        shutil.copy2(root / 'work' / f'{name}.eval.log', d / 'eval.log')
    for folder in ('pilot', 'evidence'):
        shutil.make_archive(str(out / folder), 'zip', out, folder)
    render(runs, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Extracted full results archive')
    parser.add_argument('out', type=Path, help='Empty staging directory')
    args = parser.parse_args()
    build(args.root, args.out, Path(__file__).resolve().parent)
