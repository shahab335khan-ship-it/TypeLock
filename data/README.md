# Data

The real dataset (`typelock_v41_FINAL.csv`) is **not published**. It contains the names and keystroke timing of
69 participants, which is personal behavioural data. Place it here locally if you have it; it is git-ignored.

## Run without the private data

```bash
python scripts/generate_demo_data.py data/demo_keystrokes.csv
cd src && python train_final.py ../data/demo_keystrokes.csv
```

The synthetic generator produces the same schema (3 simulated members, 48 other people, 15 imitation attackers).
Results on synthetic data are only a pipeline check and are not comparable to the real results in the report.

## Schema (one row = one key press)

| Column | Meaning |
|---|---|
| `device_id` | anonymous ID of the collection device |
| `name` | participant name (pseudonyms in the demo data) |
| `role` | `member` (enrolled user), `other` (general participants), `attack` (imitation attempts) |
| `sitting` | typing session number |
| `trial` | one typing of one sentence |
| `mode` | `normal` / `fast` / `slow` / `mixed` / `onehand` / `atk-*` |
| `sentence_id` | index of the sentence |
| `seq` | key order inside the trial |
| `code` | key code (`KeyA`, `ShiftRight`, ...) |
| `down_ms`, `up_ms` | key press and release time in milliseconds |

## Collecting your own data
Open `collector/typelock_collector.html` in a browser, choose a name and role, type the prompted sentences, then export the CSV.
