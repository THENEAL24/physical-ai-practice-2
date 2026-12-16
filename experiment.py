"""Run the five independent PandaPickCube experiments from a pinned course checkout."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from report import PLAN, write_report

REV = "70ea0fe0e039846126bd0f87f38738b710a0d515"
URL = "https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git"
BASE = Path(__file__).resolve().parent
WORK = BASE / "work"
RESULTS = BASE / "results"
SOURCE = WORK / "course"


def checkout():
    WORK.mkdir(exist_ok=True)
    if not SOURCE.exists():
        subprocess.run(["git", "clone", URL, str(SOURCE)], check=True)
    subprocess.run(["git", "cat-file", "-e", REV + "^{commit}"], cwd=SOURCE, check=True)
    for name in ("config.py", "train.py", "inference.py", "device_utils.py"):
        code = subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=SOURCE)
        (WORK / name).write_bytes(code)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected version of the course code: {old}")
    return text.replace(old, new)


def train_code(source, change):
    # The course seed is passed to the environment. Also seed the initial network.
    source = replace_once(source, "    args = parse_args()",
                          "    args = parse_args()\n    torch.manual_seed(args.seed)")
    marker = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
    lines = ["    " + change] if change else []
    lines += ['    with open(os.path.join(log_dir, "scales.json"), "w") as out:',
              '        json.dump(env_cfg.reward_config.scales.to_dict(), out)', marker]
    return replace_once(source, marker, "\n".join(lines))


def inference_code(source):
    # Keep the original rollout, stopping rule and success calculation, omit MP4/GUI.
    start = source.index("        traj_subset =")
    end = source.index("    n = len(total_rewards)", start)
    source = source[:start] + source[end:]
    start = source.index('    print(f"\\nСохранение видео:')
    end = source.index("def main():", start)
    source = source[:start] + "\n\n" + source[end:]
    return replace_once(source, "        run_interactive(env, policy, args, env_cfg, is_dict_obs)",
                        "        run_record(env, policy, args, env_cfg, is_dict_obs, None)")


def run_logged(command, path):
    env = dict(os.environ, MUJOCO_GL="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               PYTHONUNBUFFERED="1", PYTHONHASHSEED="1")
    print(" ".join(command), flush=True)
    with path.open("w") as log, subprocess.Popen(
        command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", env=env
    ) as proc:
        current = ""
        last = time.monotonic()
        for line in proc.stdout:
            log.write(line)
            if "Learning iteration" in line:
                current = line.strip()
            progress = "ETA:" in line and time.monotonic() - last > 45
            if progress or "Итого:" in line or "завершено за" in line:
                if progress:
                    print(current, flush=True)
                print(line.strip(), flush=True)
                log.flush()
                last = time.monotonic()
    text = path.read_text()
    if proc.returncode:
        raise RuntimeError(f"{path}\n{text[-2500:]}")
    return text


def final_checkpoint(folder, iterations):
    files = [p for p in folder.glob("model_*.pt") if p.stem[6:].isdigit()]
    if not files:
        raise FileNotFoundError("No checkpoint")
    checkpoint = max(files, key=lambda p: int(p.stem[6:]))
    if int(checkpoint.stem[6:]) != iterations - 1:
        raise ValueError(f"Incomplete training: {checkpoint.name}")
    return checkpoint


def read_curve(folder, iterations):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    tags = [s for s in events.Tags()["scalars"] if s.lower() == "train/mean_reward"]
    if len(tags) != 1:
        raise ValueError(events.Tags()["scalars"])
    pairs = [(r.step, r.value) for r in events.Scalars(tags[0])]
    if not pairs or pairs[-1][0] != iterations - 1 or any(not math.isfinite(y) for _, y in pairs):
        raise ValueError("Missing or non-finite final mean_reward")
    return pairs


def parse_eval(text):
    episodes = []
    pattern = (r"Эпизод (\d+)/10: reward = ([\d.eE+-]+), захват: ([✔✘]), "
               r"успех: ([✔✘]) \(расстояние до цели = ([\d.]+) м")
    for n, reward, grip, success, dist in re.findall(pattern, text):
        episodes.append(dict(seed=41 + int(n), reward=float(reward), grasp=grip == "✔",
                             success=success == "✔", distance_m=float(dist)))
    if [ep["seed"] for ep in episodes] != list(range(42, 52)):
        raise ValueError("Expected 10 ordered evaluation episodes")
    hits = sum(ep["success"] for ep in episodes)
    grips = sum(ep["grasp"] for ep in episodes)
    if f"Итого: захватов {grips}/10, success rate = {hits}/10," not in text:
        raise ValueError("Inconsistent evaluation summary")
    return episodes


def experiment(name, original):
    change, iterations = PLAN[name]
    folder = WORK / "logs" / name
    output = RESULTS / name
    output.mkdir(parents=True, exist_ok=True)
    if (output / "data.json").exists():
        print(f"{name}: results already saved")
        return
    args = ["--max_iters", str(iterations)] if iterations != 1001 else []
    command = ["python3", "train.py", *args, "--exp_name", name]
    finished = folder / "finished.json"
    if not finished.exists():
        if folder.exists():
            folder.rename(folder.with_name(f"{name}.partial-{time.time_ns()}"))
        (WORK / "train.py").write_text(train_code(original, change))
        text = run_logged(command, WORK / f"{name}.log")
        seconds = int(re.search(r"Обучение завершено за (\d+) с", text)[1])
        finished.write_text(json.dumps({"seconds": seconds, "change": change, "iterations": iterations}))
    meta = json.loads(finished.read_text())
    if (meta["change"], meta["iterations"]) != PLAN[name]:
        raise ValueError("Existing run does not match the plan")
    checkpoint = final_checkpoint(folder, iterations)
    pairs = read_curve(folder, iterations)
    config = json.loads((folder / "config.json").read_text())
    scales = json.loads((folder / "scales.json").read_text())
    if config["max_iterations"] != iterations or config["seed"] != 1:
        raise ValueError("Unexpected PPO setup")
    infer = ["python3", "inference.py", "--checkpoint", str(checkpoint.relative_to(WORK)),
             "--episodes", "10"]
    text = run_logged(infer, WORK / f"{name}.eval.log")
    episodes = parse_eval(text)
    (output / "curve.csv").write_text("iteration,mean_reward\n" +
                                      "".join(f"{i},{y}\n" for i, y in pairs))
    shutil.copyfile(folder / "config.json", output / "ppo.json")
    data = dict(**meta, name=name, source=REV, command=" ".join(command), infer=" ".join(infer),
                checkpoint=checkpoint.name, scales=scales, learning_rate=config["algorithm"]["learning_rate"],
                mean_reward=pairs[-1][1], episodes=episodes)
    tmp = output / "data.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "data.json")
    print(name, "mean_reward", data["mean_reward"], "SR", sum(e["success"] for e in episodes), "/10")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=PLAN)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Для серии требуется CUDA. Выберите GPU в Colab.")
    print(torch.cuda.get_device_name(0))
    checkout()
    original = (WORK / "train.py").read_text()
    path = WORK / "inference.py"
    path.write_text(inference_code(path.read_text()))
    for name in ([args.only] if args.only else PLAN):
        experiment(name, original)
        write_report(RESULTS)


if __name__ == "__main__":
    main()
