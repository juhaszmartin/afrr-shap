"""Every file in configs/ has to load; an experiment file only lists what differs from default.yaml."""

import tempfile
import unittest
from pathlib import Path

# the module, not its functions: pytest would run test_start and test_end as tests
from afrr_shap import config as cfg


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.default = cfg.load_config(cfg.DEFAULT_CONFIG_PATH)

    def load(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.yaml"
            path.write_text(text)
            return cfg.load_config(path)

    def test_every_config_file_loads(self):
        files = [
            cfg.DEFAULT_CONFIG_PATH,
            *sorted((cfg.CONFIG_DIR / "experiments").glob("*.yaml")),
        ]
        self.assertGreater(len(files), 1)
        for path in files:
            with self.subTest(path.name):
                config = cfg.load_config(path)
                self.assertEqual(set(config), set(self.default))
                self.assertEqual(config["countries"], self.default["countries"])
                self.assertLess(cfg.dev_start(config), cfg.test_start(config))
                self.assertLess(cfg.test_start(config), cfg.test_end(config))

    def test_missing_settings_come_from_the_default_file(self):
        config = self.load("training:\n  seeds: 3\n")
        self.assertEqual(config["training"], {**self.default["training"], "seeds": 3})
        for key in set(self.default) - {"training"}:
            with self.subTest(key):
                self.assertEqual(config[key], self.default[key])

    def test_lists_are_replaced(self):
        config = self.load("models: [naive, nn]\n")
        self.assertEqual(config["models"], ["naive", "nn"])

    def test_an_empty_dev_split_is_refused(self):
        start = self.default["data"]["dev_start"]
        with self.assertRaises(ValueError):
            self.load(f'data:\n  test_start: "{start}"\n')


if __name__ == "__main__":
    unittest.main()
