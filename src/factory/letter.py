"""A letter, drawn on an A4 page, then photographed: a bill, a bank notice, an appointment, a parcel
waiting, a fine; in English, French or Taiwan's Chinese; every name, place and number invented.

Its truth is what is printed on it, exactly as printed: from, to, date, subject, reference, amount,
due, phone. Every value of the truth is drawn on the page (the tests check it).
"""

import datetime
import json
import random

from faker import Faker
from PIL import Image, ImageDraw, ImageFont

from .photo import photograph, scan
from .text import FAKER

FONTS = {"sans": ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
         "serif": ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc")}
TC = 3
PAGE = (1240, 1754)  # A4 at 150 dots per inch
FIELDS = ["from", "to", "date", "subject", "reference", "amount", "due", "phone"]
LETTER_PROMPT = ("Read this letter. Write its details as one JSON object, only what is printed and exactly as "
                 "printed: from, to, date, subject, reference, amount, due, phone.")

MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"],
          "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
                 "novembre", "décembre"]}
STEMS = "永昌華信泰安宏興和康聯豐盛達新光鼎祥裕隆億誠遠嘉"
REAL = {"新光", "華泰", "安泰", "永豐", "台新", "國泰", "中信", "兆豐", "玉山", "元大", "富邦", "聯邦", "遠東", "日盛",
        "華南", "合作", "嘉興", "宏達", "鼎泰", "誠品", "裕隆", "遠傳", "興達", "億光", "光寶", "聯發"}

WORDS = {
    "en": {"ref": ["Account number", "Reference", "Customer no."], "amount": ["Amount due", "Total to pay", "Amount"],
           "due": ["Due date", "Pay by", "Deadline"], "phone": ["Customer service", "Questions? Call", "Contact us"],
           "dear": "Dear {to},", "close": ["Sincerely,", "Kind regards,", "Best regards,"], "date": "Date"},
    "fr": {"ref": ["Numéro de compte", "Référence", "N° client"], "amount": ["Montant à payer", "Total à régler", "Montant"],
           "due": ["Date limite", "À payer avant le", "Échéance"], "phone": ["Service client", "Une question ? Appelez le", "Contact"],
           "dear": "Bonjour {to},", "close": ["Cordialement,", "Veuillez agréer nos salutations distinguées.", "Bien à vous,"],
           "date": "Date"},
    "zh": {"ref": ["帳號", "編號", "客戶編號"], "amount": ["應繳金額", "本期應繳", "金額"], "due": ["繳費期限", "截止日期", "期限"],
           "phone": ["客服專線", "如有疑問請洽", "聯絡電話"], "dear": "{to} 您好：", "close": ["敬祝 順心", "謹此通知", "敬啟"],
           "date": "日期"},
}

KINDS = {
    "bill": {
        "en": {"subject": "Your {service} bill for {month}", "body": [
            "Thank you for being a customer. Your {service} bill for {month} is ready.",
            "Please pay {amount} by {due} to avoid a late fee. You can pay online, by bank transfer or at any convenience store."],
            "service": ["electricity", "water", "internet", "mobile phone", "gas"]},
        "fr": {"subject": "Votre facture {service} de {month}", "body": [
            "Merci de votre confiance. Votre facture {service} de {month} est disponible.",
            "Merci de régler {amount} avant le {due} pour éviter des frais de retard. Vous pouvez payer en ligne ou par virement."],
            "service": ["d'électricité", "d'eau", "internet", "de téléphone mobile", "de gaz"]},
        "zh": {"subject": "{month}份{service}帳單", "body": [
            "感謝您的使用，您{month}份的{service}帳單已經出帳。",
            "請於{due}前繳納{amount}，以免產生滯納金。您可以透過網路銀行、轉帳或超商繳費。"],
            "service": ["電費", "水費", "網路費", "電信費", "瓦斯費"]},
    },
    "bank": {
        "en": {"subject": "Credit card statement", "body": [
            "Your statement for {month} is now available. The minimum payment is {amount}.",
            "Please make sure the payment reaches us by {due}. If you have already paid, please disregard this letter."]},
        "fr": {"subject": "Relevé de votre carte bancaire", "body": [
            "Votre relevé de {month} est disponible. Le paiement minimum est de {amount}.",
            "Merci de vous assurer que le paiement nous parvienne avant le {due}. Si vous avez déjà payé, merci de ne pas tenir compte de ce courrier."]},
        "zh": {"subject": "信用卡帳單通知", "body": [
            "您{month}份的信用卡帳單已出帳，最低應繳金額為{amount}。",
            "請於{due}前完成繳款。若您已繳款，請忽略本通知。"]},
    },
    "appointment": {
        "en": {"subject": "Your appointment confirmation", "body": [
            "We confirm your appointment with the {department} department on {due}.",
            "Please arrive fifteen minutes early and bring this letter and your health insurance card. To change the date, call us."]},
        "fr": {"subject": "Confirmation de votre rendez-vous", "body": [
            "Nous vous confirmons votre rendez-vous au service de {department} le {due}.",
            "Merci d'arriver quinze minutes en avance avec ce courrier et votre carte Vitale. Pour changer la date, appelez-nous."]},
        "zh": {"subject": "門診預約通知", "body": [
            "您已預約{department}門診，看診時間為{due}。",
            "請提前十五分鐘報到，並攜帶本通知及健保卡。如需更改時間，請來電告知。"]},
        "department": {"en": ["cardiology", "dermatology", "family medicine", "ophthalmology", "dental"],
                       "fr": ["cardiologie", "dermatologie", "médecine générale", "ophtalmologie", "soins dentaires"],
                       "zh": ["心臟內科", "皮膚科", "家庭醫學科", "眼科", "牙科"]},
    },
    "parcel": {
        "en": {"subject": "A parcel is waiting for you", "body": [
            "We could not deliver your parcel because no one was home.",
            "You can collect it at our {place} counter until {due}. A handling fee of {amount} applies. Bring this notice and an ID."]},
        "fr": {"subject": "Un colis vous attend", "body": [
            "Nous n'avons pas pu vous remettre votre colis en votre absence.",
            "Vous pouvez le retirer à notre point relais {place} jusqu'au {due}. Des frais de {amount} s'appliquent. Munissez-vous de cet avis et d'une pièce d'identité."]},
        "zh": {"subject": "包裹待領通知", "body": [
            "您的包裹因無人簽收而無法投遞。",
            "請於{due}前至{place}門市領取，需支付手續費{amount}，並攜帶本通知及身分證件。"]},
    },
    "fine": {
        "en": {"subject": "Notice of parking violation", "body": [
            "A vehicle registered in your name was parked in a no-parking zone on {date}.",
            "The fine is {amount}. Please pay by {due}. After this date, the amount may increase."]},
        "fr": {"subject": "Avis de contravention", "body": [
            "Un véhicule à votre nom a été constaté en stationnement interdit le {date}.",
            "L'amende s'élève à {amount}. Merci de la régler avant le {due}. Passé ce délai, le montant pourra être majoré."]},
        "zh": {"subject": "違規停車罰單", "body": [
            "您名下車輛於{date}在禁止停車區域停車。",
            "罰鍰金額為{amount}，請於{due}前繳納，逾期將依法加重處罰。"]},
    },
}
ORG = {"bill": {"en": ["{last} Energy", "{city} Water Services", "{last} Telecom"], "fr": ["{last} Énergie", "Eaux de {city}", "{last} Télécom"],
                "zh": ["{stem}電力股份有限公司", "{stem}自來水公司", "{stem}電信"]},
       "bank": {"en": ["{last} Savings Bank", "First {city} Bank"], "fr": ["Banque {last}", "Crédit {city}"], "zh": ["{stem}商業銀行", "{stem}銀行"]},
       "appointment": {"en": ["{city} General Hospital", "{last} Family Clinic"], "fr": ["Centre hospitalier de {city}", "Cabinet médical {last}"],
                       "zh": ["{stem}綜合醫院", "{stem}診所"]},
       "parcel": {"en": ["{last} Express", "{city} Parcel Service"], "fr": ["{last} Express", "Colis {city}"], "zh": ["{stem}物流", "{stem}快遞"]},
       "fine": {"en": ["City of {city} Parking Services"], "fr": ["Ville de {city}, service du stationnement"], "zh": ["{stem}市停車管理處"]}}


def stem(rng: random.Random) -> str:
    while True:
        s = "".join(rng.sample(STEMS, 2))
        if s not in REAL:
            return s


def date_text(lang: str, d: datetime.date, rng: random.Random) -> str:
    if lang == "en":
        return rng.choice([f"{MONTHS['en'][d.month - 1]} {d.day}, {d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}"])
    if lang == "fr":
        return rng.choice([f"{d.day} {MONTHS['fr'][d.month - 1]} {d.year}", f"{d.day:02d}/{d.month:02d}/{d.year}"])
    return rng.choice([f"{d.year}年{d.month}月{d.day}日", f"{d.year - 1911}年{d.month}月{d.day}日", f"{d.year}/{d.month:02d}/{d.day:02d}"])


def clock_text(lang: str, minute: int, rng: random.Random) -> str:
    h, m = divmod(minute, 60)
    if lang == "en":
        return f"{h % 12 or 12}:{m:02d} {'PM' if h >= 12 else 'AM'}"
    if lang == "fr":
        return rng.choice([f"{h} h {m:02d}", f"{h:02d}:{m:02d}"])
    return rng.choice([f"{'下午' if h >= 12 else '上午'}{h % 12 or 12}:{m:02d}", f"{h:02d}:{m:02d}"])


def money(lang: str, value: float, rng: random.Random) -> str:
    if lang == "en":
        return f"${value:,.2f}"
    if lang == "fr":
        return f"{value:,.2f} €".replace(",", " ").replace(".", ",")
    whole = round(value * 30)
    return rng.choice([f"新台幣{whole:,}元", f"NT${whole:,}", f"{whole:,}元"])


def compose(seed: int, lang: str | None = None) -> dict:
    """The letter's content: what is printed where, and its truth."""
    rng = random.Random(seed)
    lang = lang or rng.choice(["en", "fr", "zh"])
    fake = Faker(FAKER[lang])
    fake.seed_instance(seed)
    kind = rng.choice(list(KINDS))
    words, t = WORDS[lang], KINDS[kind][lang]
    sent = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(0, 700))
    due_day = sent + datetime.timedelta(days=rng.randrange(7, 40))
    month = MONTHS[lang][sent.month - 1] if lang != "zh" else f"{sent.month}月"
    if kind == "appointment":
        due = f"{date_text(lang, due_day, rng)} {clock_text(lang, rng.randrange(8 * 60, 17 * 60, 15), rng)}"
    else:
        due = date_text(lang, due_day, rng)
    amount = money(lang, round(rng.uniform(4, 400), 2), rng) if kind != "appointment" else None
    city = fake.city() if lang != "zh" else stem(rng)
    org = rng.choice(ORG[kind][lang]).format(last=fake.last_name(), city=city, stem=stem(rng))
    to = fake.name()
    values = {"to": to, "month": month, "amount": amount, "due": due, "date": date_text(lang, sent - datetime.timedelta(days=rng.randrange(1, 9)), rng),
              "service": rng.choice(t.get("service", [""])),
              "department": rng.choice(KINDS["appointment"].get("department", {}).get(lang, [""])),
              "place": fake.street_name() if lang != "zh" else f"{stem(rng)}{rng.choice(['路', '街'])}"}
    subject = t["subject"].format(**values)
    body = [p.format(**values) for p in t["body"]]
    reference = fake.bothify(rng.choice(["??-######", "#########", "##-####-####", "?#######"])).upper()
    phone = fake.phone_number()
    printed_date = date_text(lang, sent, rng)
    rows = [(rng.choice(words["ref"]), reference)]
    if amount:
        rows.append((rng.choice(words["amount"]), amount))
    rows.append((rng.choice(words["due"]), due))
    truth = {"from": org, "to": to, "date": printed_date, "subject": subject, "reference": reference,
             "amount": amount, "due": due, "phone": phone}
    truth = {k: truth[k] for k in FIELDS if truth.get(k)}
    return {"lang": lang, "kind": kind, "org": org, "org_address": fake.address().replace("\n", ", "), "to": to,
            "to_address": fake.address().split("\n"), "date": printed_date, "subject": subject, "body": body, "rows": rows,
            "phone_label": rng.choice(words["phone"]), "phone": phone, "dear": words["dear"].format(to=to),
            "close": rng.choice(words["close"]), "signature": org, "truth": truth, "rng": rng}


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: int) -> list[str]:
    from .chat import wrap as chat_wrap
    return chat_wrap(text, fnt, width)


def draw(c: dict) -> tuple[Image.Image, list[str]]:
    """The A4 page, and every string drawn on it."""
    rng = c["rng"]
    regular, bold = FONTS[rng.choice(["sans", "serif"])]
    f = lambda size, b=False: ImageFont.truetype(bold if b else regular, size, index=TC)
    paper = rng.choice([(255, 255, 255), (252, 251, 247), (248, 248, 244)])
    img = Image.new("RGB", PAGE, paper)
    d = ImageDraw.Draw(img)
    ink, grey = (25, 25, 30), (95, 95, 105)
    brand = rng.choice([(0, 90, 160), (190, 40, 40), (20, 120, 80), (110, 60, 150), (220, 120, 0)])
    left, right, y = 120, PAGE[0] - 120, 110
    drawn = []

    def text(xy, s, fnt, fill=ink, anchor="la"):
        d.text(xy, s, font=fnt, fill=fill, anchor=anchor)
        drawn.append(s)

    shape = rng.choice(["circle", "square", "bar"])
    if shape == "circle":
        d.ellipse((left, y, left + 74, y + 74), fill=brand)
    elif shape == "square":
        d.rounded_rectangle((left, y, left + 74, y + 74), radius=14, fill=brand)
    else:
        d.rectangle((0, 0, PAGE[0], 18), fill=brand)
    text((left + (96 if shape != "bar" else 0), y + 8), c["org"], f(44, True), brand)
    text((left + (96 if shape != "bar" else 0), y + 64), c["org_address"], f(22), grey)
    y = 300
    text((left, y), c["to"], f(28))
    for k, line in enumerate(c["to_address"]):
        text((left, y + 40 + 34 * k), line, f(26))
    if rng.random() < 0.5:
        text((right, y), c["date"], f(26), anchor="ra")
        y += 40 + 34 * len(c["to_address"]) + 50
    else:
        y += 40 + 34 * len(c["to_address"]) + 40
        text((left, y), c["date"], f(26))
        y += 70
    ref_label, ref = c["rows"][0]
    text((left, y), f"{ref_label}: {ref}" if c["lang"] != "zh" else f"{ref_label}：{ref}", f(26))
    drawn.append(ref)
    y += 60
    subject_line = c["subject"] if c["lang"] != "zh" else f"主旨：{c['subject']}"
    text((left, y), subject_line, f(32, True))
    drawn.append(c["subject"])
    y += 80
    body = f(27)
    text((left, y), c["dear"], body)
    y += 60
    for paragraph in c["body"]:
        for line in wrap(paragraph, body, right - left):
            text((left, y), line, body)
            y += 42
        y += 22
    drawn.extend(c["body"])
    y += 20
    for label, value in c["rows"][1:]:
        d.line((left, y, right, y), fill=(200, 200, 205), width=2)
        text((left + 10, y + 16), label, f(27))
        text((right - 10, y + 16), value, f(27, True), anchor="ra")
        y += 70
    d.line((left, y, right, y), fill=(200, 200, 205), width=2)
    y += 70
    text((left, y), c["close"], body)
    text((left, y + 50), c["signature"], f(27, True))
    if rng.random() < 0.5:  # a payment slip's bar code, to be ignored
        bx, by = left, PAGE[1] - 300
        for k in range(90):
            w = rng.choice([2, 3, 5])
            if rng.random() < 0.6:
                d.rectangle((bx, by, bx + w, by + 90), fill=ink)
            bx += w + 2
    sep = ": " if c["lang"] != "zh" else "："
    text((left, PAGE[1] - 150), f"{c['phone_label']}{sep}{c['phone']}", f(26), grey)
    drawn.append(c["phone"])
    return img, drawn


def make(seed: int, split: str, lang: str | None = None) -> dict:
    c = compose(seed, lang)
    page, _ = draw(c)
    rng = c["rng"]
    photo = rng.random() < 0.8
    image = photograph(page, rng) if photo else scan(page, rng)
    truth = c["truth"]
    return {"image": image, "quality": rng.randrange(60, 93), "truth": truth, "answer": json.dumps(truth, ensure_ascii=False),
            "prompt": LETTER_PROMPT, "language": c["lang"], "style": f"{c['kind']}-{'photo' if photo else 'scan'}"}
