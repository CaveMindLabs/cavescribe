"""What the factories write: sentences from MASSIVE (people's own words, the same requests in English,
French and Taiwan's Chinese, CC BY 4.0), short chat replies, and invented details (Faker).

    bash scripts/lab.sh --cpu python -m factory.text     # brings MASSIVE's three languages once

Each split draws from its own part of MASSIVE (train, validation, test), so no sentence of the test
screens was ever seen in training.
"""

import random
import re
from functools import lru_cache

import pyarrow.parquet as pq
from faker import Faker
from huggingface_hub import snapshot_download

from cavescribe.settings import DATA, SETTINGS

LOCALES = {"en": "en-US", "fr": "fr-FR", "zh": "zh-TW"}
FAKER = {"en": "en_US", "fr": "fr_FR", "zh": "zh_TW"}
PARTS = {"train": "train", "dev": "validation", "test": "test"}
MASSIVE = DATA / "massive"

FILLERS = {
    "en": ["ok", "Okay!", "haha", "lol", "Sure", "Thanks!", "See you", "On my way", "Sounds good", "No worries",
           "Yes", "Nope", "Wait what?", "Really?", "omg", "Good night", "Got it", "Same", "Let me check",
           "I'm here", "Coming!", "Perfect", "Maybe later", "Not yet", "Call me"],
    "fr": ["ok", "D'accord", "Merci !", "À plus", "Ça marche", "Oui", "Non", "mdr", "Trop bien", "Bonne nuit",
           "J'arrive", "Pas de souci", "Ah bon ?", "Grave", "Carrément", "Je regarde", "Parfait", "Plus tard",
           "Pas encore", "Appelle-moi", "Bien reçu", "Je suis là", "Ok ça roule", "Super"],
    "zh": ["好", "好啊", "哈哈哈", "對啊", "謝謝", "沒問題", "等等", "真的嗎？", "晚安", "我到了", "收到", "嗯嗯",
           "好喔", "OK", "了解", "我看一下", "完美", "晚點再說", "還沒", "打給我", "可以啊", "我在路上了", "讚"],
}

QUESTION = {
    "en": re.compile(r"^(what|when|where|who|why|how|can|could|is|are|do|does|did|will|would|should|have|has)\b"),
    "fr": re.compile(r"^(est-ce|quel|quelle|quels|quelles|comment|qui|où|quand|pourquoi|combien|peux|pouvez|as-tu|y a-t-il)\b"),
    "zh": re.compile(r"(嗎|呢|什麼|怎麼|哪|幾|多少|是否|有沒有)"),
}

TEMPLATES = {
    "en": ["Meet me at {address} at {time}", "{name}'s number is {phone}", "It was {price} in the end",
           "The order number is {code}", "Can you be there by {time}?", "I paid {price}, send me half",
           "See you on {day} at {time}", "My new address: {address}"],
    "fr": ["Rendez-vous au {address} à {time}", "Le numéro de {name} : {phone}", "Ça a coûté {price} au final",
           "Le numéro de commande est {code}", "Tu peux être là à {time} ?", "J'ai payé {price}, envoie-moi la moitié",
           "On se voit {day} à {time}", "Ma nouvelle adresse : {address}"],
    "zh": ["{time}在{address}見", "{name}的電話是{phone}", "最後花了{price}", "訂單編號是{code}",
           "你{time}可以到嗎？", "我付了{price}，你轉一半給我", "{day}{time}見", "我的新地址：{address}"],
}
DAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "tomorrow", "tonight"],
    "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche", "demain", "ce soir"],
    "zh": ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日", "明天", "今晚"],
}


def fetch() -> None:
    data = SETTINGS["text"]
    snapshot_download(data["name"], repo_type="dataset", revision=data["revision"],
                      allow_patterns=[f"{locale}/*" for locale in LOCALES.values()], local_dir=MASSIVE)
    for lang in LOCALES:
        print(lang, {split: len(sentences(lang, split)) for split in PARTS})


@lru_cache(maxsize=None)
def sentences(lang: str, split: str) -> tuple[str, ...]:
    files = sorted((MASSIVE / LOCALES[lang] / PARTS[split]).glob("*.parquet"))
    found = []
    for file in files:
        found.extend(pq.read_table(file, columns=["utt"]).column("utt").to_pylist())
    return tuple(s.strip() for s in found if s and s.strip())


class Writer:
    """Writes chat messages in one language, from one split's sentences, with one seed."""

    def __init__(self, lang: str, split: str, rng: random.Random):
        self.lang, self.split, self.rng = lang, split, rng
        self.fake = Faker(FAKER[lang])
        self.fake.seed_instance(rng.randrange(2**31))

    def time(self) -> str:
        h, m = self.rng.randrange(7, 23), self.rng.choice([0, 15, 30, 45, 10, 20, 40, 50, 5])
        if self.lang == "zh":
            return self.rng.choice([f"{h}:{m:02d}", f"{h}點{m}分" if m else f"{h}點"])
        if self.lang == "fr":
            return f"{h}h{m:02d}" if m else f"{h}h"
        return self.rng.choice([f"{h}:{m:02d}", f"{h % 12 or 12}:{m:02d} {'pm' if h >= 12 else 'am'}"])

    def price(self) -> str:
        n = self.rng.choice([self.rng.randrange(50, 3000), round(self.rng.uniform(3, 200), 2)])
        if self.lang == "zh":
            return f"{int(n)}元"
        if self.lang == "fr":
            return f"{n:.2f} €".replace(".", ",") if isinstance(n, float) else f"{n} €"
        return f"${n:.2f}" if isinstance(n, float) else f"${n}"

    def detail(self) -> str:
        fields = {"address": self.fake.street_address(), "time": self.time(), "name": self.fake.first_name(),
                  "phone": self.fake.phone_number(), "price": self.price(), "code": self.fake.bothify("??#####").upper(),
                  "day": self.rng.choice(DAYS[self.lang])}
        return self.rng.choice(TEMPLATES[self.lang]).format(**fields)

    def sentence(self) -> str:
        s = self.rng.choice(sentences(self.lang, self.split))
        if self.lang != "zh":
            if self.rng.random() < 0.6:
                s = s[0].upper() + s[1:]
            if QUESTION[self.lang].search(s.lower()) and self.rng.random() < 0.7:
                s += " ?" if self.lang == "fr" and self.rng.random() < 0.6 else "?"
            elif self.rng.random() < 0.35:
                s += self.rng.choice([".", "!"])
        elif QUESTION["zh"].search(s) and self.rng.random() < 0.6:
            s += "？"
        return s

    def message(self) -> str:
        r = self.rng.random()
        if r < 0.5:
            return self.sentence()
        if r < 0.7:
            return self.rng.choice(FILLERS[self.lang])
        if r < 0.85:
            joiner = "" if self.lang == "zh" else " "
            return joiner.join([self.sentence(), self.sentence()][: self.rng.choice([2, 2, 3])])
        return self.detail()

    def name(self) -> str:
        return self.fake.name() if self.lang == "zh" else self.fake.first_name()

    def names(self, count: int) -> list[str]:
        out = []
        while len(out) < count:
            n = self.name()
            if n not in out:
                out.append(n)
        return out


if __name__ == "__main__":
    fetch()
