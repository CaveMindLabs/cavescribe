"""The joiner: overlapping screens become one conversation, scrolled down or up, repeats kept, gaps shown."""

import unittest

from cavescribe.join import join

CHAT = [{"type": "label", "text": "Hier"}] + [
    {"type": "message", "side": side, "text": text, "time": f"18:{k:02d}"}
    for k, (side, text) in enumerate([("them", "On mange où ?"), ("me", "ok"), ("me", "ok"), ("them", "好啊"),
                                      ("me", "Chez Léa à 19h"), ("them", "Parfait"), ("me", "J'arrive"),
                                      ("them", "See you"), ("me", "👍"), ("them", "Bonne nuit")])]


def windows(items, size, step):
    return [items[i:i + size] for i in range(0, max(1, len(items) - size + step), step)]


class Join(unittest.TestCase):
    def test_scrolled_down(self):
        screens = [[{"type": "chat", "title": "Léa"}] + w for w in windows(CHAT, 5, 2)]
        self.assertEqual(join(screens), [{"type": "chat", "title": "Léa"}] + CHAT)

    def test_scrolled_up(self):
        screens = list(reversed(windows(CHAT, 5, 2)))
        self.assertEqual(join(screens), CHAT)

    def test_a_repeated_message_is_kept_twice(self):
        joined = join([CHAT[:3], CHAT[1:6]])
        self.assertEqual([i.get("text") for i in joined].count("ok"), 2)

    def test_screens_sharing_no_whole_message_are_simply_joined(self):
        joined = join([CHAT[:3], CHAT[3:]])
        self.assertEqual(joined, CHAT)


if __name__ == "__main__":
    unittest.main()
