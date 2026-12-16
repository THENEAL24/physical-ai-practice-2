"""Reproduce the reduced comparison. No published data are overwritten."""
import argparse
import json
from pathlib import Path
import re
import shutil
from statistics import median

import experiment as engine

SHORT = {
    "short_50": ("", 50),
    "box_target_strong_101": (engine.PLAN["box_target_strong"][0], 101),
    "qpos_strong_101": (engine.PLAN["qpos_strong"][0], 101),
    "box_target_half_101": (engine.PLAN["box_target_half"][0], 101),
}
ROOT = Path(__file__).resolve().parent


def parse_curve(log):
    """Read RSL-RL iteration numbers, rewards and cumulative elapsed time."""
    values = {}
    chunks = re.split(r"Learning iteration (\d+)/\d+", log)
    for it, block in zip(chunks[1::2], chunks[2::2]):
        reward = re.search(r"Mean reward:\s*([-+.\deE]+)", block)
        elapsed = re.search(r"Time elapsed:\s*(\d+):(\d+):(\d+)", block)
        if reward and elapsed:
            h, m, s = map(int, elapsed.groups())
            values[int(it)] = (float(reward[1]), h*3600 + m*60 + s)
    return values


def control_row(folder, step, log, command):
    values = parse_curve(log)
    reward, seconds = values[step]
    filename = f"model_{step}.pt"
    eps = engine.parse_eval((folder / "eval.log").read_text())
    return dict(name=folder.name, iterations=step+1, change="", command=command,
                checkpoint=filename, seconds=seconds, mean_reward=reward, episodes=eps,
                infer=f"python3 inference.py --checkpoint logs/baseline/{filename} --episodes 10",
                curve=[(i, v[0]) for i, v in values.items() if i <= step])


def combine(folder, command, late):
    from csv import DictReader
    log = (folder / "baseline.log").read_text()
    runs = [control_row(folder / "control_101", 100, log, command)]
    default_scales = json.loads((folder / "scales.json").read_text())
    for name, (change, n) in SHORT.items():
        d = folder / name
        row = json.loads((d / "data.json").read_text())
        if row["name"] != name or row["iterations"] != n or row["change"] != change:
            raise ValueError(f"{name}: wrong settings")
        if row["checkpoint"] != f"model_{n-1}.pt" or row["source"] != engine.REV:
            raise ValueError(f"{name}: checkpoint or source")
        expected = default_scales.copy()
        if change:
            field, weight = change.split(" = ")
            expected[field.split(".")[-1]] = float(weight)
        if row["scales"] != expected or row["learning_rate"] != .001:
            raise ValueError(f"{name}: unexpected scales or initial learning rate")
        with (d / "curve.csv").open() as stream:
            row["curve"] = [(int(r["iteration"]), float(r["mean_reward"])) for r in DictReader(stream)]
        if row["curve"][-1] != (n - 1, row["mean_reward"]):
            raise ValueError(f"{name}: wrong final reward")
        runs.append(row)
    if late:
        runs.append(control_row(folder / "control_601", 600, log, command))
    for row in runs:
        if [ep["seed"] for ep in row["episodes"]] != list(range(42, 52)):
            raise ValueError("Check evaluation seeds")
        row["successes"] = sum(ep["success"] for ep in row["episodes"])
        row["lifts"] = sum(ep["grasp"] for ep in row["episodes"])
        row["median_cm"] = round(median(ep["distance_m"] for ep in row["episodes"]) * 100, 2)
        row["delta_pp"] = 10*(row["successes"] - runs[0]["successes"])
        row["delta_reward"] = round(row["mean_reward"] - runs[0]["mean_reward"], 2)
    return runs


def export(runs, out):
    import csv
    out.mkdir(exist_ok=True, parents=True)
    for key, fields in [
        ("metrics", "name iterations checkpoint seconds mean_reward delta_reward successes delta_pp lifts median_cm command change infer"),
        ("episodes", "name seed grasp success distance_m reward"),
        ("curves", "name iteration mean_reward"),
    ]:
        with (out / (key + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields.split(), extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for row in runs:
                if key == "metrics":
                    writer.writerow(row)
                elif key == "episodes":
                    writer.writerows(dict(name=row["name"], **ep) for ep in row["episodes"])
                else:
                    writer.writerows(dict(name=row["name"], iteration=i, mean_reward=y)
                                     for i, y in row["curve"])
    for row in runs:
        print(f'{row["name"]}: {row["mean_reward"]:.2f}, SR {row["successes"]}/10, '
              f'lifts {row["lifts"]}/10, {row["seconds"]} s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--late", action="store_true", help="Also evaluate the baseline at update 601")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Select a CUDA runtime")
    engine.WORK = ROOT / "work" / ("late" if args.late else "quick")
    engine.SOURCE = engine.WORK / "course"
    engine.RESULTS = engine.WORK / "results"
    engine.WORK.mkdir(exist_ok=True, parents=True)
    engine.checkout()
    original = (engine.WORK / "train.py").read_text()
    path = engine.WORK / "inference.py"
    path.write_text(engine.inference_code(path.read_text()))
    count = 601 if args.late else 101
    engine.PLAN.update(SHORT)
    engine.PLAN["baseline"] = ("", count)
    engine.experiment("baseline", original)
    src = engine.WORK / "logs" / "baseline"
    out = engine.RESULTS
    shutil.copy(src / "scales.json", out)
    shutil.copy(engine.WORK / "baseline.log", out)
    for step in ([100, 600] if args.late else [100]):
        d = out / f"control_{step+1}"
        d.mkdir(exist_ok=True)
        if step == count - 1:
            shutil.copy(engine.WORK / "baseline.eval.log", d / "eval.log")
        else:
            engine.run_logged(["python3", "inference.py", "--checkpoint",
                               f"logs/baseline/model_{step}.pt", "--episodes", "10"], d / "eval.log")
    for name in SHORT:
        engine.experiment(name, original)
    cmd = f"python3 train.py --max_iters {count} --exp_name baseline"
    export(combine(out, cmd, args.late), ROOT / "quick_results")


if __name__ == "__main__":
    main()
