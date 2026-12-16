"""Generate a comparison from verified runs only. Requires matplotlib for plots."""
import csv
import json
from pathlib import Path
from statistics import mean, median

PLAN = {
    "baseline": ("", 1001),
    "max_iters_500": ("", 500),
    "box_target_strong": ("env_cfg.reward_config.scales.box_target = 40.0", 1001),
    "qpos_strong": ("env_cfg.reward_config.scales.robot_target_qpos = 30.0", 1001),
    "box_target_half": ("env_cfg.reward_config.scales.box_target = 4.0", 1001),
}


def sr(run):
    return sum(e["success"] for e in run["episodes"])


def chart(root, runs):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    colors = ["#17365c", "#e78028", "#008773", "#ab4565", "#655cb5"]
    for (name, data), color in zip(runs.items(), colors):
        with (root / name / "curve.csv").open() as f:
            rows = list(csv.DictReader(f))
        x = [int(r["iteration"]) for r in rows]
        y = [float(r["mean_reward"]) for r in rows]
        if x[-1] != data["iterations"] - 1 or y[-1] != data["mean_reward"]:
            raise ValueError(f"{name}: inconsistent curve")
        ax = axes[0 if name in ("baseline", "max_iters_500") else 1]
        ax.plot(x, y, alpha=0.24, color=color, lw=0.8)
        ax.plot(x, [mean(y[max(0, i-19):i+1]) for i in range(len(y))],
                color=color, lw=2, label=name)
    for ax, title in zip(axes, ["Длительность обучения", "Веса награды"]):
        ax.set_title(title, loc="left")
        ax.set_ylabel("mean_reward")
        ax.grid(axis="y", alpha=.2)
        if ax.lines:
            ax.legend(frameon=False)
    axes[1].set_xlabel("Итерация PPO")
    fig.savefig(root / "curves.png", dpi=150)
    plt.close(fig)


def write_report(root):
    runs = {n: json.loads((root / n / "data.json").read_text())
            for n in PLAN if (root / n / "data.json").exists()}
    if not runs:
        raise ValueError("No complete runs")
    b = runs.get("baseline")
    md = ["# PandaPickCube · результаты", "", f"Завершено {len(runs)} из {len(PLAN)} запусков.",
          "", "| Опыт | Изменение кода | Команда | Награда | Δ награды | SR | Δ SR, п.п. | Секунды | Поведение |",
          "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for name, run in runs.items():
        eps = run["episodes"]
        if len(eps) != 10 or run["name"] != name or (run["change"], run["iterations"]) != PLAN[name]:
            raise ValueError(name)
        if b:
            expected = dict(b["scales"])
            if run["change"]:
                key, value = run["change"].split(" = ")
                expected[key.split(".")[-1]] = float(value)
            if run["scales"] != expected or run["learning_rate"] != b["learning_rate"]:
                raise ValueError(f"{name}: unexpected configuration")
        hits = sr(run)
        grips = sum(e["grasp"] for e in eps)
        lost = sum(e["grasp"] and not e["success"] for e in eps)
        dist = median(e["distance_m"] for e in eps)
        desc = f"Подъём выше 20 см в {grips}/10. После подъёма вне цели в {lost}/10. Медиана ошибки {dist*100:.1f} см."
        diff = f'{run["mean_reward"] - b["mean_reward"]:+.2f}' if b and run != b else "—"
        delta = f"{10*(hits-sr(b)):+d}" if b and run != b else "—"
        code = run["change"] or "—"
        md.append(f'| [{name}]({name}/data.json) | `{code}` | `{run["command"]}` | '
                  f'{run["mean_reward"]:.2f} | {diff} | {hits}/10 | {delta} | {run["seconds"]} | {desc} |')
    chart(root, runs)
    md += ["", "![Кривые обучения](curves.png)", "",
           "Тонкие линии показывают исходные значения, толстые — среднее за последние 20 итераций. "
           "В таблице приведено последнее несглаженное значение.", ""]
    if b:
        md.append(f'Начальный learning_rate по конфигурации PPO равен {b["learning_rate"]}.')
    if all(n in runs for n in list(PLAN)[:4]):
        variants = list(PLAN)[1:4]
        def biggest(f):
            sizes = {n: abs(f(runs[n])-f(b)) for n in variants}
            return ", ".join(n for n, d in sizes.items() if d == max(sizes.values()))
        md += ["", "## Сравнение с базовой политикой", "",
               f"Наибольшее абсолютное изменение награды дали {biggest(lambda r: r['mean_reward'])}, "
               f"по доле успехов сильнее всего от исходного результата отличаются {biggest(sr)}. "
               f"При 500 итерациях время составило {runs['max_iters_500']['seconds']/b['seconds']:.0%} "
               f"от базового, число переносов изменилось с {sr(b)} до {sr(runs['max_iters_500'])} при той же функции награды. "
               f"Усиление близости куба к цели дало {sr(runs['box_target_strong'])}/10 успешных эпизодов, "
               f"а усиление награды за позу руки — {sr(runs['qpos_strong'])}/10. "
               "Робот может сохранять выгодную позу без переноса куба, поэтому рост награды за позу сам по себе ничего не говорит о доставке. "
               "Для выбора политики использую SR, поскольку он измеряет один и тот же результат при всех весах."]
    if b and "box_target_half" in runs:
        r = runs["box_target_half"]
        d = r["mean_reward"] - b["mean_reward"]
        h = sr(r)-sr(b)
        md += ["", "## Самостоятельный опыт", "",
               "Гипотеза до запуска — при уменьшении box_target с 8 до 4 снизятся и награда, и SR. "
               "При одинаковой траектории уменьшится вклад близости к цели, а у агента будет меньше стимула завершить перенос.",
               "", f"Награда изменилась на {d:+.2f}, SR на {h*10:+d} п.п. "
               f"Прогноз по награде {'подтвердился' if d < 0 else 'не подтвердился'}, "
               f"по переносу {'подтвердился' if h < 0 else 'не подтвердился'}. "
               + ("Обе метрики изменились в одну сторону. " if d*h > 0 else
                  "Одинакового направления изменения у метрик нет. ")
               + ("Снижение SR согласуется с ослаблением поощрения за доставку. " if h < 0 else
                  "Даже меньшего веса могло хватить для попадания в радиус 5 см. ")
               + "Один эпизод меняет оценку на 10 п.п. Для проверки устойчивости нужны повторные обучения с разными seed."]
    (root / "README.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    write_report(Path(__file__).resolve().parent / "results")
