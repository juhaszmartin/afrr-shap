import unittest

import numpy as np
import shap
import torch

from afrr_shap.modeling.network import MultiOutputNN
from scripts.run_shap_all import deep_shap


class DeepShapTests(unittest.TestCase):
    """The batched DeepSHAP of the pipeline must give the values of the shap library."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = MultiOutputNN(12, 3).eval()
        self.background = torch.randn(40, 12)
        self.samples = torch.randn(9, 12)
        self.samples[:, 5] = self.background[:, 5] = 1.0  # constant input
        self.samples[0] = self.background[0]  # a pair without any difference

    def test_equals_the_library(self):
        values, expected = deep_shap(self.model, self.background, self.samples, chunk=4)
        explainer = shap.DeepExplainer(self.model, self.background)
        library = explainer.shap_values(self.samples, check_additivity=False)
        if isinstance(library, list):
            library = np.stack(library, axis=-1)
        self.assertEqual(values.shape, (9, 12, 3))
        np.testing.assert_allclose(values, library, atol=1e-6)
        np.testing.assert_allclose(expected, explainer.expected_value, atol=1e-6)

    def test_values_add_up_to_the_forecast(self):
        values, expected = deep_shap(self.model, self.background, self.samples)
        with torch.no_grad():
            forecast = self.model(self.samples).numpy()
        np.testing.assert_allclose(values.sum(axis=1) + expected, forecast, atol=1e-5)
        self.assertTrue((values[:, 5] == 0).all())


if __name__ == "__main__":
    unittest.main()
