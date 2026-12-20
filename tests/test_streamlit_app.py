import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitChatTest(unittest.TestCase):
    def test_faq_selection_prefills_chat_input_without_submitting(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)

        app.button[1].click().run(timeout=30)

        self.assertEqual(app.chat_input[0].value, "Compare 50-inch TVs by price.")
        self.assertEqual(app.session_state["messages"], [])
        self.assertEqual(len(app.exception), 0)

    def test_overlong_chat_query_is_rejected_without_submission(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)

        app.chat_input[0].set_value("x" * 2001).run(timeout=30)

        self.assertEqual(app.session_state["messages"], [])
        self.assertIn(
            "Please shorten your question",
            app.warning[0].value,
        )


if __name__ == "__main__":
    unittest.main()
