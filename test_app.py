"""Run with python -m unittest -v from the project directory."""
import unittest
from unittest.mock import patch

import app
from train import FIELDS, fit_model, split_data

SAMPLE = dict(age=35, bmi=26.5, children=2, sex="female", smoker="no", region="northwest")


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_form(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        for field in FIELDS:
            self.assertIn(f'name="{field}"', page.text)

    def test_examples(self):
        for status, expected in [("no", 6731.61), ("yes", 19735.60)]:
            response = self.client.post("/predict", json=dict(SAMPLE, smoker=status))
            self.assertEqual(response.json, {"predicted_charges": expected})

    def test_all_held_out_predictions(self):
        # Compare HTTP results with a fresh fit, allowing only display rounding.
        train, test = split_data()
        expected = fit_model(train).predict(test[FIELDS])
        for row, value in zip(test[FIELDS].to_dict("records"), expected):
            response = self.client.post("/predict", json=row)
            self.assertEqual(response.status_code, 200)
            self.assertAlmostEqual(response.json["predicted_charges"], value, delta=0.00501)

    def test_boundaries(self):
        for age, bmi, children in [(18, 15.96, 0), (64, 53.13, 5)]:
            row = dict(SAMPLE, age=age, bmi=bmi, children=children)
            self.assertEqual(self.client.post("/predict", json=row).status_code, 200)

    def test_invalid_profiles(self):
        changes = [dict(age=x) for x in (17, 65, "35", 35.5, None, True)]
        changes += [dict(bmi=x) for x in (0, 54, float("nan"), float("inf"))]
        changes += [dict(children=-1), dict(children=6), dict(children=False),
                    dict(smoker="maybe"), dict(region="west"), dict(sex=[]), dict(extra=1)]
        missing = SAMPLE.copy()
        del missing["region"]
        for row in [[], {}, missing] + [dict(SAMPLE, **change) for change in changes]:
            with self.subTest(row=row):
                response = self.client.post("/predict", json=row)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.json["error"])

    def test_bad_requests(self):
        for body, content, status in [("{", "application/json", 400),
                                      ("{}", "text/plain", 415),
                                      (" " * 5000, "application/json", 413)]:
            response = self.client.post("/predict", data=body, content_type=content)
            self.assertEqual(response.status_code, status)
            self.assertIn("error", response.json)

    def test_unavailable_and_failed_model(self):
        with patch.object(app, "model", None):
            self.assertEqual(self.client.post("/predict", json=SAMPLE).status_code, 503)
        with patch.object(app.model, "predict", side_effect=RuntimeError("test failure")):
            with self.assertLogs(app.app.logger, level="ERROR"):
                response = self.client.post("/predict", json=SAMPLE)
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("test failure", response.text)


if __name__ == "__main__":
    unittest.main()
