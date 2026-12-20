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


if __name__ == "__main__":
    unittest.main()
