"""Offline checks. All data are temporary fixtures, never experiment results."""
import tempfile
import unittest
from pathlib import Path
from quick import SHORT, parse_curve
from experiment import PLAN, final_checkpoint, parse_eval, train_code


class Checks(unittest.TestCase):
    def test_elapsed(self):
        log = ("Learning iteration 100/1001\nMean reward: 556.48\n"
               "Time elapsed: 0:08:59\nLearning iteration 101/1001\n")
        self.assertEqual(parse_curve(log), {100: (556.48, 539)})

    def test_short_budget(self):
        self.assertEqual(SHORT["short_50"], ("", 50))
        self.assertEqual({n for change, n in SHORT.values() if change}, {101})
        self.assertEqual(len({change for change, n in SHORT.values() if change}), 3)

    def test_isolation(self):
        src = ("def main():\n    args = parse_args()\n"
               "    raw_env = registry.load(ENV_NAME, config=env_cfg)\n")
        for change, _ in PLAN.values():
            code = train_code(src, change)
            compile(code, "train.py", "exec")
            self.assertEqual(code.count("reward_config.scales.") - 1, int(bool(change)))
            if change:
                self.assertLess(code.index(change), code.index("registry.load"))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            for i in (0, 50, 450, 499):
                (p / f"model_{i}.pt").touch()
            self.assertEqual(final_checkpoint(p, 500).name, "model_499.pt")
            with self.assertRaises(ValueError):
                final_checkpoint(p, 1001)

    def test_success_and_grasp(self):
        log = "".join(f"Эпизод {i}/10: reward = 1.00, захват: ✔, успех: ✘ "
                      "(расстояние до цели = 0.050 м, threshold = 0.05 м)\n" for i in range(1, 11))
        total = "Итого: захватов 10/10, success rate = 0/10, средняя награда 1.00"
        self.assertFalse(any(ep["success"] for ep in parse_eval(log + total)))
        for broken in (log, log.split("\n", 1)[1] + total, log + total.replace("= 0", "= 1")):
            with self.assertRaises(ValueError):
                parse_eval(broken)


if __name__ == "__main__":
    unittest.main()
