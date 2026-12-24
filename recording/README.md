# The recording part: the cutter and the synthetic recordings

- `src/cutter/`: a screen recording becomes the screenshots a person would have taken one by one, in
  order, none missing, none repeated, the recorder's own controls left out. No model.
- `src/synth/`: synthetic recordings of chats and pages in English, French and Traditional Chinese, with
  their truth, drawn from `testdata/scenarios/`.
- `tests/`: every scenario is cut and checked against its truth and against `testdata/golden/`.

Run from the repository's root (Docker only; the container has no network):

```
bash scripts/recording/test.sh
bash scripts/recording/synth.sh chat-to-article -o /data/runs/demo
bash scripts/recording/cutter.sh cut /data/recordings/chat.mp4 -o /data/runs/chat
```

`/data/recordings` and `/data/runs` are the data folder (`DATA_DIR` in `.env`, default
`$HOME/cavescribe-data`), outside the repository: put your own recordings in its `recordings/`.
