"""Scoring: a perfect answer, a skipped message, a wrong side, a letter's fields."""

import json
import unittest

from cavescribe.score import score_chat, score_letter, total

TRUTH = [{"type": "chat", "title": "Famille"}, {"type": "label", "text": "Hier"},
         {"type": "message", "side": "them", "name": "Léa", "text": "On mange à quelle heure ?", "time": "18:02"},
         {"type": "message", "side": "me", "text": "19h", "time": "18:03"},
         {"type": "picture", "side": "them", "time": "18:05"},
         {"type": "message", "side": "them", "text": "好啊", "time": "18:06"}]


def lines(items):
    return "\n".join(json.dumps(i, ensure_ascii=False) for i in items)


class Scores(unittest.TestCase):
    def test_a_perfect_chat(self):
        s = score_chat(lines(TRUTH), TRUTH)
        self.assertEqual((s["messages"], s["text_exact"], s["side_right"], s["time_right"], s["name_right"]), (3, 3, 3, 3, 1))
        self.assertEqual((s["screen_exact"], s["title_right"], s["labels_right"], s["pictures_found"]), (1, 1, 1, 1))

    def test_a_skipped_message_does_not_shift_the_others(self):
        answer = [t for t in TRUTH if t.get("text") != "19h"]
        answer[-1] = {**answer[-1], "side": "me"}
        s = score_chat(lines(answer), TRUTH)
        self.assertEqual((s["text_exact"], s["side_right"], s["screen_exact"]), (2, 1, 0))

    def test_letters(self):
        truth = {"from": "Banque Roux", "amount": "12,50 €", "due": "3 mars 2026"}
        self.assertEqual(score_letter(json.dumps(truth, ensure_ascii=False), truth)["letter_exact"], 1)
        s = score_letter('{"from": "Banque Roux", "amount": "12.50 €", "due": "3 mars 2026", "phone": "01"}', truth)
        self.assertEqual((s["fields_right"], s["invented_fields"], s["letter_exact"]), (2, 1, 0))
        self.assertEqual(total([s], "letter")["%"]["fields_right"], 66.7)


if __name__ == "__main__":
    unittest.main()
