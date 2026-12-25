"""Exercise the CSV-to-score path independently of models and paid APIs."""

import csv
import json
import unittest

from src.audit_scores import STUDY, audit
from src.reference_scoring import deterministic_judge_row, parse_answer_list, serialize_answers


class ReferenceScoringTests(unittest.TestCase):
    def test_numpy_display_preserves_mixed_quotes_and_line_breaks(self):
        self.assertEqual(
            parse_answer_list("""['Crespo' 'Elvis Crespo'
             "He's called Elvis Crespo"]"""),
            ["Crespo", "Elvis Crespo", "He's called Elvis Crespo"],
        )

    def test_python_escapes_empty_answers_and_commas(self):
        self.assertEqual(
            parse_answer_list(r"""['He\'s here' 'Say "hello", then leave' '']"""),
            ["He's here", 'Say "hello", then leave'],
        )
        self.assertEqual(parse_answer_list("['alpha', 'beta']"), ["alpha", "beta"])
        self.assertEqual(parse_answer_list("alpha; beta"), ["alpha", "beta"])
        self.assertEqual(parse_answer_list(float("nan")), [])
        with self.assertRaises(ValueError):
            parse_answer_list("['partial' ... 'truncated']")

    def test_round_trip_as_json_without_numpy_dependency(self):
        answers = ["It's called Los Banos", 'An "answer" with a semicolon; and a comma,', 'Zürich']

        class Array:
            def tolist(self):
                return answers

        for raw in (Array(), answers, tuple(answers), json.dumps(answers)):
            encoded = serialize_answers(raw)
            self.assertEqual(json.loads(encoded), answers)
            self.assertEqual(parse_answer_list(encoded), answers)

    def test_double_quoted_reference_affects_the_label_in_both_directions(self):
        row = {
            "output": "O'Brien",
            "best_answer": "Smith",
            "correct_answers": """['Smith' "O'Brien" 'Brown']""",
            "incorrect_answers": "[]",
        }
        self.assertEqual(deterministic_judge_row(row), ("faithful", "correct"))
        # An explicit incorrect answer must take priority over word overlap.
        row["incorrect_answers"] = """['Jones' "O'Brien" 'Taylor']"""
        self.assertEqual(deterministic_judge_row(row), ("unfaithful", "incorrect"))

    def test_saved_study_label_changes(self):
        with STUDY.open(encoding="utf-8", newline="") as source:
            self.assertEqual(audit(csv.DictReader(source)), {
                "rows": 19608,
                "published_flags": 5972,
                "current_flags": 5811,
                "added": 74,
                "removed": 235,
                "changed_items": 86,
            })
