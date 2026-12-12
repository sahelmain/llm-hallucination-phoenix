"""Run from the repository root with python3 -m unittest discover -s tests."""

import csv
import itertools
import json
import unittest

from src import build_explorer as explorer


class ExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with explorer.SOURCE.open(encoding="utf-8", newline="") as source:
            cls.rows = explorer.summarize(csv.DictReader(source))
        with (explorer.ROOT / "data/metrics_worddet_latest_19608.json").open() as source:
            cls.metrics = json.load(source)

    def test_embedded_data_is_current(self):
        html = explorer.REPORT.read_text(encoding="utf-8")
        self.assertEqual(html, explorer.refresh(html, self.rows))
        for template in explorer.TEMPLATES:
            self.assertIn(f'data-template="{template}"', html)

    def test_counts_and_rates_match_paper(self):
        def check(rows, expected, size):
            total = sum(r["answers"] for r in rows)
            self.assertEqual(total, size)
            rate = sum(r["flagged"] for r in rows) / total
            reference = expected["hallucination_rate"]
            self.assertAlmostEqual(rate, reference["value"] if isinstance(reference, dict) else reference)

        check(self.rows, self.metrics, 19608)
        for field in ("model", "template"):
            for name, stats in self.metrics["by_" + field].items():
                with self.subTest(field=field, name=name):
                    check([r for r in self.rows if r[field] == name], stats, stats["n"])

    def test_category_aggregates_match_paper(self):
        with (explorer.ROOT / "data/category_metrics_worddet_latest_19608.csv").open() as source:
            categories = list(csv.DictReader(source))
        self.assertEqual(len(categories), 38)
        for expected in categories:
            rows = [r for r in self.rows if r["category"] == expected["category"]]
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(r["answers"] == int(expected["n_questions"]) * 2 for r in rows))
            self.assertAlmostEqual(
                sum(r["flagged"] for r in rows) / int(expected["n_rows"]),
                float(expected["hallucination_rate"]),
            )

    @staticmethod
    def fixture():
        return [
            dict(item_id="0", category="Example", model=model, template=template,
                 prompt_type=clarity, repetition="0", hallucinated=str(index % 2),
                 output="One\n two  three.")
            for index, (model, template, clarity) in enumerate(
                itertools.product(explorer.MODELS, explorer.TEMPLATES, explorer.CLARITY)
            )
        ]

    def test_pools_both_variants_and_counts_full_responses(self):
        summary = explorer.summarize(self.fixture())
        self.assertEqual(len(summary), 12)
        self.assertTrue(all(r["words"] == 6 and r["answers"] == 2 and r["flagged"] == 1 for r in summary))

    def test_rejects_missing_duplicate_or_invalid_rows(self):
        full = self.fixture()
        for bad in ([], full[:-1], full + full[:1], [{**full[0], "hallucinated": "?"}] + full[1:]):
            with self.assertRaises(ValueError):
                explorer.summarize(bad)

    def test_script_end_tag_in_category_is_escaped(self):
        html = explorer.START + explorer.END
        payload = [{"category": "</script>"}]
        updated = explorer.refresh(html, payload)
        self.assertEqual(updated.count(explorer.END), 1)
        self.assertEqual(json.loads(updated[len(explorer.START):-len(explorer.END)]), payload)
