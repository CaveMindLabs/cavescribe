# Cavescribe

Reads a **photo of a letter**, a **chat screenshot** or a **screen recording of a whole chat** into clean,
structured text, in English, French and Traditional Chinese. A small vision model does it, fine-tuned for
exactly this, and all of it runs on your own machine.

**See it work**, in 89 seconds, on YouTube:

<a href="https://youtu.be/oAxzmhSRtb4"><img src="docs/shots/video.jpg" width="560" alt="The demo video: a letter and a whole chat read on a laptop"></a>

**A letter**, photographed at an angle with a shadow across it, and what the model writes:

<img src="docs/examples/letter.jpg" width="330" alt="A photographed bill, at an angle, a shadow across it">

```json
{"from": "Blevins Energy", "to": "Melissa Garcia", "date": "08/02/2027",
 "subject": "Your internet bill for August", "reference": "FT-370254",
 "amount": "$111.50", "due": "August 31, 2027", "phone": "001-299-948-7497"}
```

**A chat screen**, and some of what the model writes:

<img src="front/demo-files/screen.png" width="290" alt="A chat screen in dark mode">

```json
{"type": "chat", "title": "Alyssa"}
{"type": "message", "side": "them", "text": "Start playing my most recent podcast", "time": "9:24 AM"}
{"type": "message", "side": "them", "text": "My new address: 91458 Chad Ridges", "time": "9:33 AM"}
{"type": "message", "side": "me", "text": "Wait what?", "time": "9:50 AM"}
{"type": "picture", "side": "them", "time": "10:09 AM"}
```

Every name, place and number here is invented: the examples are generated, like all those the model
learned from.

The model is [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with 10.8 million added weights,
trained in 1 hour 38 minutes on a laptop's graphics card (RTX 4060, 8 GB). The trained weights:
[CaveMindLabs/cavescribe](https://huggingface.co/CaveMindLabs/cavescribe) on Hugging Face.

## How good it is

Measured on 100 chat screens and 100 letters kept out of the training: 1,075 messages and 784 details.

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

The base model is not left to guess: its prompts name everything it must write and, for a chat, show the
exact form. Each row is its best result among the questions tried: the messages alone for the first three
rows, the messages with their senders' names for the fourth (on the 30 screens that show names).

<!-- languages -->

| After the training | English | French | Traditional Chinese |
|---|---:|---:|---:|
| Chat messages read exactly | 98.6% | 97.8% | 98.3% |
| Whole screens right, to the last character | 77.5% | 75.9% | 71.0% |
| Letter details read exactly | 99.6% | 100.0% | 100.0% |
| Whole letters right, to the last character | 97.1% | 100.0% | 100.0% |

<!-- end -->

**A whole recording** is harder: it is cut into screens, each screen is read, and the messages are joined
into one conversation. Nine recordings, scrolled slowly, in quick flings, upward, back and forth, under a
floating button or a notification panel, in a look the model never saw in training:

<!-- recordings -->

|  | Recordings | Screens cut from them | Messages they show | Read exactly, once each |
|---|---:|---:|---:|---:|
| On the graphics card | 9 | 50 | 252 | 226 (89.7%) |
| On the processor | 9 | 50 | 252 | 222 (88.1%) |

<!-- end -->

### What it gets wrong

- **Real photos and real chats have not been measured.** Every figure above comes from generated
  examples. Expect less on a crumpled letter or a chat app that looks different, and do not expect it to
  read handwriting.
- **It sometimes corrects a spelling mistake instead of copying it**: "sacremento" came back as
  "sacramento". Of the 18 messages not read exactly, 12 have a word changed, often in this way, and 6
  were left out.
- **The edges of a screen**: a message cut in half by the screen's edge is sometimes written, and one
  that is just whole is sometimes left out.
- **The time printed on a picture** is misread now and then.

Check an amount or a date before you act on it.

## Run it

You need Docker, about 15 GB of disk and 8 GB of memory. On Windows, use Git Bash.

```bash
git clone https://github.com/CaveMindLabs/cavescribe.git
cd cavescribe
bash scripts/lab.sh --cpu python -m cavescribe.fetch   # once: the model, about 1.8 GB
bash scripts/serve.sh                                  # then open http://127.0.0.1:8360
```

With an NVIDIA card, `bash scripts/serve.sh --gpu`. To stop, `bash scripts/serve.sh --stop`. The first
start builds the containers, which takes a while. To use the page from a phone on the same network, start
it with `CAVESCRIBE_BIND=0.0.0.0`.

<!-- speed -->

|  | Graphics card (RTX 4060, 8 GB) | Processor |
|---|---:|---:|
| A letter | 6 s | 19 s |
| One screen of a recording | 18 s | 38 s |

<!-- end -->

<img src="docs/shots/start.png" width="230" alt="The page, on a phone"> <img src="docs/shots/letter.png" width="230" alt="A letter read"> <img src="docs/shots/conversation.png" width="230" alt="A recording read into one conversation">

To use the model alone, in a few lines of Python, see
[its page](https://huggingface.co/CaveMindLabs/cavescribe).

## How it works

1. **Cut** (`recording/`). A screen recording becomes the screens you would have captured one by one: in
   order, none missing, none twice, whatever floats over the chat ignored. No model: it follows the
   movement of the page, then picks still, sharp frames that overlap a little.
2. **Read** (`src/cavescribe/reader.py`). The model turns each screen or photo into JSON, one object per
   line.
3. **Join** (`src/cavescribe/join.py`). Where two screens overlap, their messages are matched as a block,
   so each one is kept once, and a repeated "ok" stays repeated.
4. **Ask**. Questions about what was read are answered by the same model, without the added weights.

The service has two halves, which can run on two machines (how to: [deploy/](deploy/README.md)):

- **The front** (`src/cavescribe/front.py`) has the page, the uploads, the cutting and the joining, and no
  model: a small server is enough.
- **The reader** has the model. It has no way out to the internet, no port open on the machine and no
  privileges, and it never opens a file a visitor sent: the front draws each picture again first.

Nothing is kept: a file lives in memory, or in a temporary folder deleted when its reading ends.

## Do it all again

Each step is one command. The graphics card is needed only where the table says so.

| Step | Command | On the laptop |
|---|---|---|
| The sentences | `bash scripts/lab.sh --cpu python -m factory.text` | seconds |
| The tests | `bash scripts/lab.sh --cpu python -m unittest` and `bash scripts/recording/test.sh` | 2 minutes |
| A few examples to look at | `bash scripts/lab.sh --cpu python -m factory.build samples` | seconds |
| Every example, 10,300 pictures | `bash scripts/lab.sh --cpu python -m factory.build all` | less than an hour |
| The base model, before any training | `bash scripts/lab.sh python -m cavescribe.evaluate base --prompt messages` | 30 minutes, card |
| The same, for the names | `bash scripts/lab.sh --cpu python -m cavescribe.evaluate base --prompt names --device cpu` | 29 minutes |
| The training | `bash scripts/lab.sh python -m cavescribe.train --name mine` | 1 h 38 min, card |
| The trained model | `bash scripts/lab.sh python -m cavescribe.evaluate ours runs/mine` | 52 minutes, card |
| The recordings | `bash scripts/door.sh`, then `bash scripts/lab.sh python -m cavescribe.door runs/mine` | 15 minutes, card |
| The tables above | `bash scripts/lab.sh --cpu python -m cavescribe.report` | seconds |

The published model is `runs/published`. The tables are written from `results/`, never by hand. Every
setting, the random seed and the exact versions of the base model and of the sentences are in
[settings.toml](settings.toml).

## How it was made

- **The examples are drawn, so every right answer is known** (`src/factory/`). 6,000 chat screens: four
  looks that resemble the common chat apps without any logo or name, light and dark, one-to-one and
  groups. 3,000 letters: bills, bank statements, appointments, parcels and fines, drawn on a page, then
  "photographed" at an angle, in uneven light, or scanned.
- **The words** are people's own requests from Amazon's MASSIVE dataset in the three languages, mixed
  with short replies and invented names, addresses, prices and phone numbers. The test screens draw
  theirs from the part of the dataset the training never saw.
- **The method** is LoRA: the base model stays as it is and small added weights learn the task. Only the
  language part is trained, and only the answer counts in the loss.
- **Why the smallest model**: before any training, the 0.8B read 88% of the messages exactly and guessed
  who sent them. The 2B read well but stopped after one message on 9 screens of 12, and its training did
  not fit on the laptop's card.

## License and credits

The code and the trained weights: [PolyForm Noncommercial 1.0.0](LICENSE.md). Read it, run it, change it
and share it for any noncommercial purpose. For a commercial use, or for a full system like this on your own
machines or on a cloud server you own, write to [CaveMindLabs](https://github.com/CaveMindLabs).

The base model: Qwen3.5-0.8B, by the Qwen team, Apache 2.0. The sentences: MASSIVE, by Amazon (Jack
FitzGerald and colleagues, 2022, [arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), CC BY 4.0, itself
built on SLURP; they are placed in invented chats, sometimes two in one message. The invented details:
Faker.
