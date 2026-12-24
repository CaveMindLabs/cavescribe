"""How a model's answer is read and scored (no graphics card needed)."""

import unittest

from cavescribe.firstlook import answer_of, parse, score

ITEMS = [
    {"kind": "day", "text": "Mardi"},
    {"kind": "message", "side": "me", "text": "On se retrouve devant la gare à sept heures.", "time": "09:03"},
    {"kind": "picture", "side": "them", "time": "09:04"},
    {"kind": "message", "side": "them", "text": "我等一下再傳照片給你。", "time": "09:07"},
]


class Reading(unittest.TestCase):
    def test_json_lines_in_a_fence(self):
        answer = '```json\n{"side": "me", "text": "a", "time": "09:03"},\n{"side": "them", "text": "b", "time": "09:07"}\n```'
        self.assertEqual([p["text"] for p in parse(answer)], ["a", "b"])

    def test_one_json_list(self):
        self.assertEqual(len(parse('[{"side": "me", "text": "a"}, {"side": "them", "text": "b"}]')), 2)

    def test_one_object_over_several_lines(self):
        answer = '```json\n{\n  "side": "them",\n  "text": "a b",\n  "time": "09:02"\n}\n```'
        self.assertEqual(parse(answer), [{"side": "them", "text": "a b", "time": "09:02"}])

    def test_a_messages_list(self):
        self.assertEqual(len(parse('{"messages": [{"text": "a"}, {"text": "b"}]}')), 2)

    def test_prose_is_no_message(self):
        self.assertEqual(parse("I cannot read this picture."), [])

    def test_score_counts_text_side_and_time(self):
        predicted = [{"side": "me", "text": "On se retrouve  devant la gare à sept heures.", "time": "09:03"},
                     {"side": "me", "text": "我等一下再傳照片給你。", "time": "09:08"}]
        self.assertEqual(score(predicted, ITEMS), {"messages": 2, "text_exact": 2, "side_right": 1, "time_right": 1, "predicted": 2})

    def test_the_answer_to_learn_lists_messages_only(self):
        lines = answer_of(ITEMS).splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("我等一下再傳照片給你。", lines[1])


if __name__ == "__main__":
    unittest.main()
