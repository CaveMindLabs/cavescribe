# Working on this repository

- What it is and how it runs: `README.md`. Every choice: `settings.toml`.
- **This repository is public.** Nothing private goes in it: no names of clients or employers, no working
  notes, no tokens, and no domain, server or address of a running service: those live in `.env` and
  `deploy/secrets.env`, which git ignores.
- **Heavy files never go in git**: models, examples and weights live in the Docker volume `store` (or where
  `.env` says) and on Hugging Face.
- **Personal photos and recordings** stay in the data folder, outside the repository. The recording
  container has no network.
- The test part plays no role in any choice.
- No figure in a table is typed by hand: `python -m cavescribe.report` writes the tables of `README.md` and
  `cards/MODEL_CARD.md` from `results/`.
- Simple American English, no long dashes, acronyms explained at their first use.
- After a change to the code: `bash scripts/lab.sh --cpu python -m unittest` and
  `bash scripts/recording/test.sh`.
- Commits carry no co-author line.
