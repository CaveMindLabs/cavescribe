---
license: other
license_name: polyform-noncommercial-1.0.0
license_link: LICENSE.md
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: adapter
datasets:
- AmazonScience/massive
language:
- en
- fr
- zh
pipeline_tag: image-text-to-text
library_name: peft
tags:
- lora
- ocr
- document-understanding
- chat-screenshots
- structured-output
- json
---

# Cavescribe

A small vision model that reads a **photo of a letter** or a **chat screenshot** into JSON (structured text a
program can use), in English, French and Traditional Chinese. These are the added weights (a LoRA adapter,
10.8 million weights, 43 MB) for [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

The code, with a web page that also reads a whole **screen recording** of a chat, runs on your own machine:
[CaveMindLabs/cavescribe on GitHub](https://github.com/CaveMindLabs/cavescribe).

**See it work**, in 89 seconds, on YouTube:

<a href="https://youtu.be/oAxzmhSRtb4"><img src="https://huggingface.co/CaveMindLabs/cavescribe/resolve/main/examples/video.jpg" width="560" alt="The demo video: a letter and a whole chat read on a laptop"></a>

**A letter, photographed at an angle, a shadow across it:**

<img src="https://huggingface.co/CaveMindLabs/cavescribe/resolve/main/examples/letter.jpg" width="340" alt="A photographed bill">

```json
{"from": "Blevins Energy", "to": "Melissa Garcia", "date": "08/02/2027",
 "subject": "Your internet bill for August", "reference": "FT-370254",
 "amount": "$111.50", "due": "August 31, 2027", "phone": "001-299-948-7497"}
```

**A chat screen:**

<img src="https://huggingface.co/CaveMindLabs/cavescribe/resolve/main/examples/chat.png" width="300" alt="A chat screen in dark mode">

```json
{"type": "chat", "title": "Alyssa"}
{"type": "message", "side": "them", "text": "Start playing my most recent podcast", "time": "9:24 AM"}
{"type": "message", "side": "them", "text": "My new address: 91458 Chad Ridges", "time": "9:33 AM"}
...
{"type": "message", "side": "me", "text": "Wait what?", "time": "9:50 AM"}
{"type": "picture", "side": "them", "time": "10:09 AM"}
...
```

Every name, place and number is invented.

## How good it is

On 100 chat screens and 100 letters kept out of the training (1,075 messages, 784 details):

<!-- compare -->

|  | Before: the base model | After the training |
|---|---:|---:|
| Chat messages read exactly | 79.2% | **98.3%** |
| Sender right (me or them) | 56.9% | **98.3%** |
| Time right, where shown | 77.5% | **98.2%** |
| Sender's name right, in groups | 66.7% | **100.0%** |
| Letter details read exactly | 83.9% | **99.9%** |
| Amounts right | 98.8% | **100.0%** |
| Due dates right | 93.0% | **100.0%** |
| Whole letters right, to the last character | 34.0% | **99.0%** |

<!-- end -->

The base model's prompts name everything it must write and, for a chat, show the exact form. Each row is its
best result among the questions tried: the messages alone for the first three rows, the messages with their
senders' names for the fourth (on the 30 screens that show names).

<!-- languages -->

| After the training | English | French | Traditional Chinese |
|---|---:|---:|---:|
| Chat messages read exactly | 98.6% | 97.8% | 98.3% |
| Whole screens right, to the last character | 77.5% | 75.9% | 71.0% |
| Letter details read exactly | 99.6% | 100.0% | 100.0% |
| Whole letters right, to the last character | 97.1% | 100.0% | 100.0% |

<!-- end -->

## Use it

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE, REVISION = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
LETTER = ("Read this letter. Write its details as one JSON object, only what is printed and exactly as "
          "printed: from, to, date, subject, reference, amount, due, phone.")
CHAT = ("Read this chat screenshot. Messages on the right are mine, on the left theirs. Write one JSON "
        "object per line, top to bottom: the chat's title, then every label, message and picture that "
        "is wholly visible.")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForImageTextToText.from_pretrained(BASE, revision=REVISION, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
model = PeftModel.from_pretrained(model, "CaveMindLabs/cavescribe").to(device).eval()
processor = AutoProcessor.from_pretrained(BASE, revision=REVISION)


def read(path: str, prompt: str) -> str:
    image = Image.open(path).convert("RGB")
    scale = min(1, (648_000 / (image.width * image.height)) ** 0.5)  # the size it was trained on
    image = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        answer = model.generate(**inputs, max_new_tokens=700, do_sample=False)
    return processor.batch_decode(answer[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


print(read(hf_hub_download("CaveMindLabs/cavescribe", "examples/letter.jpg"), LETTER))
```

Use the two prompts exactly as they are: the model was trained with them. Made and measured with
transformers 5.27.1, peft 0.22.0 and torch 2.15.0.

## How it was made

LoRA (rank 16) on the language part of the base model, the picture part left as it is, on 6,000 chat
screens and 3,000 letters, one pass, 1 hour 38 minutes on a laptop's graphics card (RTX 4060, 8 GB). All of
the examples are drawn by a program, so every right answer is known; their sentences come from
[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), each part of the examples from its own
part of the dataset.

## What it cannot do

- **Real photos and real chats have not been measured**: every figure here comes from generated examples.
  Expect less on a crumpled letter or an app that looks different, and do not expect it to read
  handwriting.
- It sometimes corrects a spelling mistake instead of copying it ("sacremento" came back as "sacramento").
- A message cut by the edge of the screen is sometimes written, and one that is just whole sometimes left
  out.
- Five kinds of letters (bills, bank statements, appointments, parcels, fines) and their eight details.
- Check an amount or a date before you act on it.

## License and credits

[PolyForm Noncommercial 1.0.0](LICENSE.md): use it, change it and share it for any noncommercial purpose. For
a commercial use, write to [CaveMindLabs](https://github.com/CaveMindLabs).

The base model, by the Qwen team, is under Apache 2.0 and is downloaded from its own page. The sentences:
MASSIVE, by Amazon (Jack FitzGerald and colleagues, 2022,
[arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), CC BY 4.0, itself built on SLURP.
