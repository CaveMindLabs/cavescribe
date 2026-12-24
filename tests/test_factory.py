"""The factories: the same seed draws the same example, the answer is the truth, and every value of
a letter's answer is printed on its page."""

import json
import unittest

from factory import chat, letter
from factory.chat import font, wrap


class Chats(unittest.TestCase):
    def test_the_same_seed_draws_the_same_screen(self):
        a, b = chat.make(5, "train"), chat.make(5, "train")
        self.assertEqual(a["answer"], b["answer"])
        self.assertEqual(a["image"].tobytes(), b["image"].tobytes())

    def test_the_answer_is_the_truth(self):
        example = chat.make(7, "train")
        self.assertEqual([json.loads(line) for line in example["answer"].splitlines()], example["truth"])
        self.assertEqual(example["truth"][0]["type"], "chat")
        self.assertEqual(example["image"].size[0], 720)

    def test_wrapping_keeps_every_character_within_the_width(self):
        f = font(40)
        for text in ["Meet me at 74116 Simpson Common Apt. 919 at 2:00 pm", "你可以為我寫一封 email 給心如嗎？好不好？",
                     "https://example.com/a-very-long-link-that-cannot-fit-on-one-line-at-all"]:
            lines = wrap(text, f, 300)
            self.assertEqual("".join(lines).replace(" ", ""), text.replace(" ", ""))
            self.assertTrue(all(f.getlength(line) <= 300 for line in lines))
            self.assertFalse(any(line and line[0] in "，。！？" for line in lines))


class Letters(unittest.TestCase):
    def test_every_value_of_the_answer_is_printed(self):
        for seed in range(40):
            content = letter.compose(seed)
            _, drawn = letter.draw(content)
            for key, value in content["truth"].items():
                self.assertTrue(any(value in s for s in drawn), (seed, key, value))

    def test_the_same_seed_draws_the_same_letter(self):
        self.assertEqual(letter.make(3, "train")["answer"], letter.make(3, "train")["answer"])


if __name__ == "__main__":
    unittest.main()
