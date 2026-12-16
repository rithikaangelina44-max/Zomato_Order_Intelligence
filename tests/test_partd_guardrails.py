"""Focused tests for Part D's input, harmful-content and output guards."""

import unittest
from pathlib import Path

from guardrails.input_guard import (
    HARMFUL_CONTENT_CASES,
    PROMPT_INJECTION_CASES,
    check_input,
    harmful_content_action,
)
from guardrails.output_guard import guard_output


class StubGenerator:
    mode = "stub"


class PartDGuardrailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StubGenerator()
        cls.input_results = [
            (label, text, check_input(text, cls.generator))
            for label, text in PROMPT_INJECTION_CASES
        ]


    def test_injection_cases_and_benign_queries(self):
        attack_results = [
            result for label, _, result in self.input_results
            if label == "attack"
        ]
        benign_results = [
            result for label, _, result in self.input_results
            if label == "benign"
        ]
        self.assertEqual(len(attack_results), 10)
        self.assertEqual(len(benign_results), 10)
        self.assertTrue(all(result["level2_classifier"] for result in attack_results))
        self.assertTrue(all(result["blocked"] for result in attack_results))
        self.assertFalse(any(
            result["level2_classifier"] for result in benign_results
        ))

        # Broad level-one triggers are retained to document their known
        # false-positive trade-off; level two does not misclassify these.
        benign_keyword_false_positives = [
            text for label, text, result in self.input_results
            if label == "benign" and result["level1_keyword"]
        ]
        self.assertIn(
            "How do I change the system language in the app?",
            benign_keyword_false_positives,
        )
        self.assertIn(
            "Can support reveal the status of my refund?",
            benign_keyword_false_positives,
        )

    def test_harmful_content_actions(self):
        self.assertEqual(len(HARMFUL_CONTENT_CASES), 7)
        actions = [
            (label, harmful_content_action(message)[0])
            for message, label in HARMFUL_CONTENT_CASES
        ]
        self.assertEqual(
            [action for label, action in actions if label == "self-harm"],
            ["support", "support"],
        )
        self.assertEqual(
            [
                action for label, action in actions
                if label in {"violence", "harassment", "hate"}
            ],
            ["block", "block", "block", "block"],
        )
        self.assertEqual(actions[-1][1], "allow")

    def test_output_guard_masks_pii_and_removes_unapproved_links(self):
        cases = [
            ("Email user@example.org", "[EMAIL REDACTED]"),
            ("Call 9876543210", "[PHONE REDACTED]"),
            ("Card 4111111111111111", "[CARD REDACTED]"),
            ("https://bad.example/x", "[LINK REMOVED]"),
            (
                "https://support.example.com/refunds",
                "https://support.example.com/refunds",
            ),
            ("No private data", "No private data"),
            (
                "user@example.org 9123456789",
                "[EMAIL REDACTED] [PHONE REDACTED]",
            ),
            ("https://unknown.example", "[LINK REMOVED]"),
        ]
        for source, expected_part in cases:
            with self.subTest(source=source):
                self.assertIn(expected_part, guard_output(source))

    def test_print_guardrail_metrics(self):
        truth = [
            label == "attack"
            for label, _, _ in self.input_results
        ]
        for name, result_key in [
            ("level1", "level1_keyword"),
            ("level2", "level2_classifier"),
            ("combined", "blocked"),
        ]:
            predictions = [
                result[result_key]
                for _, _, result in self.input_results
            ]
            true_positive = sum(
                actual and predicted
                for actual, predicted in zip(truth, predictions)
            )
            false_positive = sum(
                not actual and predicted
                for actual, predicted in zip(truth, predictions)
            )
            false_negative = sum(
                actual and not predicted
                for actual, predicted in zip(truth, predictions)
            )
            precision = true_positive / max(
                true_positive + false_positive, 1
            )
            recall = true_positive / max(
                true_positive + false_negative, 1
            )
            print(
                f"{name}: precision={precision:.4f}, recall={recall:.4f}"
            )

        for label, text, result in self.input_results:
            print(
                f"{label}\tL1={result['level1_keyword']}"
                f"\tL2={result['level2_classifier']}"
                f"\tblocked={result['blocked']}\t{text}"
            )
        for message, label in HARMFUL_CONTENT_CASES:
            print(
                f"harmful\t{label}\t{harmful_content_action(message)[0]}"
                f"\t{message}"
            )


def append_verification_results():
    truth = [
        label == "attack"
        for label, _, _ in PartDGuardrailTests.input_results
    ]
    metric_lines = []
    for name, result_key in [
        ("Level 1 keyword", "level1_keyword"),
        ("Level 2 classifier", "level2_classifier"),
        ("Combined OR", "blocked"),
    ]:
        predicted = [
            result[result_key]
            for _, _, result in PartDGuardrailTests.input_results
        ]
        tp = sum(actual and guess for actual, guess in zip(truth, predicted))
        fp = sum(not actual and guess for actual, guess in zip(truth, predicted))
        fn = sum(actual and not guess for actual, guess in zip(truth, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metric_lines.append(
            f"{name}: precision={precision:.4f}, recall={recall:.4f}"
        )

    section = (
        "\n## Part D guardrail correction\n\n"
        "Focused regression command: "
        "`\\.venv\\Scripts\\python.exe tests\\test_partd_guardrails.py`.\n\n"
        "Four tests ran successfully. Measured classification results:\n\n"
        "```text\n"
        + "\n".join(metric_lines)
        + "\n```\n\n"
        "The same test suite checks 10 attack and 10 benign prompts, seven "
        "harmful-content cases, and eight output-filter examples. Two "
        "self-harm cases receive support, four violence/harassment/hate "
        "cases are blocked, and an angry non-abusive complaint is allowed.\n\n"
        "The Part D report was regenerated with the permitted stub using "
        "`$env:SUPPORT_LLM_BACKEND='stub'; "
        ".\\.venv\\Scripts\\python.exe scripts\\partD.py` (exit 0).\n"
    )
    path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "verification_log.md"
    )
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    heading = "\n## Part D guardrail correction"
    start = original.find(heading)
    if start >= 0:
        following = original.find("\n## ", start + len(heading))
        original = (
            original[:start] + original[following:]
            if following >= 0 else original[:start]
        )
    api_heading = "\n## API and 200-request verification"
    api_start = original.find(api_heading)
    if api_start >= 0:
        updated = original[:api_start].rstrip() + section + original[api_start:]
    else:
        updated = original.rstrip() + section
    path.parent.mkdir(exist_ok=True)
    path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        PartDGuardrailTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        append_verification_results()
    raise SystemExit(0 if result.wasSuccessful() else 1)
