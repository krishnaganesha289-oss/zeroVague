import json
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class MockPS6Completion:
    def __init__(self, *, ambiguous=False):
        self.ambiguous = ambiguous
        self.calls = []

    def __call__(self, messages, *, temperature=0.2):
        self.calls.append(messages)
        if "ambiguity detection firewall" in messages[0]["content"].lower():
            if self.ambiguous:
                return json.dumps({
                    "is_ambiguous": True,
                    "literal_meaning": "The requested section is unclear.",
                    "confusing_words": ["section"],
                    "interpretations": [
                        {
                            "id": "theory",
                            "label": "Theory section",
                            "description": "Change the theory section.",
                            "rewritten_prompt": "Explain how to change the theory section.",
                        },
                        {
                            "id": "lab",
                            "label": "Lab section",
                            "description": "Change the lab section.",
                            "rewritten_prompt": "Explain how to change the lab section.",
                        },
                    ],
                })
            return json.dumps({
                "is_ambiguous": False,
                "literal_meaning": "A clear request.",
                "confusing_words": [],
                "interpretations": [],
            })
        return "Confirmed answer without a PDF."


class KnowledgeWorkspaceFlowTests(unittest.TestCase):
    def _open_knowledge_page(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(app_path, default_timeout=15).run()
        at.session_state["active_page"] = "Knowledge Intelligence"
        at.run()
        self.assertFalse(at.exception)
        return at

    def test_request_without_pdf_keeps_existing_ps6_and_answer_flow(self):
        completion = MockPS6Completion()
        with patch("engine.OpenAICompatibleClient.complete", new=completion):
            at = self._open_knowledge_page()
            at.text_area[0].set_value("Explain why plants need sunlight.")
            at.get("form_submit_button")[0].click().run()

        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["pending_ambiguity"])
        self.assertIsNone(at.session_state["pending_knowledge"])
        self.assertEqual(len(completion.calls), 2)
        self.assertEqual(
            at.session_state["messages"][-1]["content"],
            "Confirmed answer without a PDF.",
        )
        self.assertFalse(any(
            "SOURCE EXCERPT:" in message["content"]
            for call in completion.calls
            for message in call
        ))

    def test_ambiguous_request_waits_for_explicit_user_confirmation(self):
        completion = MockPS6Completion(ambiguous=True)
        with (
            patch("engine.OpenAICompatibleClient.complete", new=completion),
            patch(
                "engine.AmbiguityFirewallEngine.update_user_preference",
                return_value=None,
            ),
        ):
            at = self._open_knowledge_page()
            at.text_area[0].set_value("Change my section.")
            at.get("form_submit_button")[0].click().run()

            self.assertFalse(at.exception)
            self.assertIsNotNone(at.session_state["pending_ambiguity"])
            self.assertEqual(len(completion.calls), 1)

            next(button for button in at.button if button.label == "Select this meaning").click().run()
            next(
                button for button in at.button
                if button.label == "Continue with this meaning"
            ).click().run()
            at.text_area(key="selected_interpretation_details").set_value(
                "Use the theory section."
            ).run()
            self.assertEqual(len(completion.calls), 1)

            next(
                button for button in at.button
                if button.label == "Confirm and generate"
            ).click().run()

        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["pending_ambiguity"])
        self.assertEqual(len(completion.calls), 2)


if __name__ == "__main__":
    unittest.main()
