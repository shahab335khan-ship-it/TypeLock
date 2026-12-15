Name: Shahzaib Shah
Roll #: 24F-Ai-107
# TypeLock: Keystroke-Dynamics Lock

[![CI](https://github.com/<your-username>/TypeLock/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/TypeLock/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-orange) ![License](https://img.shields.io/badge/license-MIT-green)

A screen lock that opens with **how you type**, not what you type. It admits three enrolled users, greets each
by name (`Welcome, <name>`), and denies everyone else, including people who watched the sentence being typed.

Built for the Machine Learning Practical (AI-3202) course at Dawood University of Engineering and Technology, Karachi.

![Lock screen](docs/lock_screen.png)

## How it works

```
Browser (lock.html)      Server (typelock_server.py)            Model
key down/up timestamps -> replay guard (reject identical timing)
                          21 speed-independent timing features -> Stage 1  GATE: ExtraTrees + SVM
                                                                  "enrolled user or outsider?"
                                                                  Stage 2  IDENTITY: SVM + LR + LDA
                                                                  "which of the 3 users?"
                          1 round = 3 steps (slow / normal / fast, random order), scores averaged
```

- **Open-set recognition.** Four classes: three members plus a `NEG` class built from 50+ other people and imitation attackers.
  The gate threshold is the 99th percentile of out-of-fold outsider round scores (about 1% false accepts per round).
- **Features.** Dwell, flight (down-down, up-down), key overlap, pauses, Shift lead/dwell, Backspace use and rhythm
  autocorrelation, all normalised by the median down-down time so they describe *style* rather than raw speed.
- **Policy.** Three tries per session, then a 30 second lockout. The browser only ever shows Granted or Denied.
- **Replay guard.** A trial whose key-to-key timing matches a stored genuine trial too closely (< 25 ms mean difference) is rejected.

## Results (real data, unseen people and unseen sessions)

| Metric (1 round = 3 steps) | Value |
|---|---|
| Member admitted with the correct name | 73.5% per round |
| Member admitted with a wrong name | 3.1% per round |
| Outsider admitted (false accept) | 1.0% per round |
| Within 3 tries: member in / outsider in | 98.1% / 3.0% |

Single-trial model comparison (member acceptance at 3% outsider FAR):

| Model | Member acceptance |
|---|---|
| Speed-only baseline | 1.3% |
| Random Forest | 24.8% |
| MLP | 39.8% |
| **Extra Trees + SVM (used)** | **51.1%** |

Evaluation: person-grouped 4-fold cross-validation (outsiders in the test fold are never seen in training), members trained on
sitting 1 and tested on sittings 2-4, plus a device-confound check. Full details in [`docs/TypeLock_Report.pdf`](docs/TypeLock_Report.pdf).

## Repository layout

```
src/         features, training, server, lock page, evaluation scripts
scripts/     synthetic demo-data generator
tests/       pytest suite
data/        dataset location (private dataset is not published, see data/README.md)
windows/     startup-lock scripts (.bat)
notebooks/   Colab notebook (training + all scripts)
collector/   browser page used to collect the keystroke data
docs/        report and figures
```

## Quick start (no private data needed)

```bash
pip install -r requirements.txt
python scripts/generate_demo_data.py data/demo_keystrokes.csv      # synthetic typists
cd src
python train_final.py ../data/demo_keystrokes.csv                  # trains, prints cross-validation, writes typelock_model.pkl
python typelock_server.py --debug                                  # open http://127.0.0.1:8765
```

With the real dataset, place it at `data/typelock_v41_FINAL.csv` and use that path instead. Numbers on the synthetic data only
verify the pipeline; they are not the results above.

Evaluation scripts (run from `src/`):

```bash
python mini_models.py   ../data/<dataset>.csv   # 10-model comparison, PCA plot, K-Means
python ablation.py      ../data/<dataset>.csv   # ExtraTrees vs SVM vs ensemble
python rounds_eval.py   ../data/<dataset>.csv   # round-level accept / wrong-name / false-accept
python confound_check.py ../data/<dataset>.csv  # device confound check
python simulate_test.py                          # simulated rounds against a running server
```

Tests: `pytest`. Colab: open `notebooks/TypeLock_Colab.ipynb` and run all cells.

## Windows startup lock

`windows/run_test.bat` runs the server with debug output. `windows/start_lock.bat` starts the server and opens Edge in kiosk mode
(exit with `Alt+F4` while testing). `windows/install_startup.bat` adds it to the Startup folder; `uninstall_startup.bat` removes it.

## Limitations

- Three enrolled users, one laptop and keyboard, a small dataset; typing habits drift over weeks.
- Not a replacement for a password: it is an additional gate after OS login and can be bypassed with `Alt+F4` or Task Manager.
- No formal evaluation against scripted or bot input beyond the replay guard.
- Per-round correct-name acceptance of 73.5% means members sometimes need a second try; this is the cost of a 1% false-accept rate.

## Privacy

The dataset and trained model are intentionally not in this repository (`.gitignore`): the data contains the names and typing timing of
69 participants and the model embeds raw member timing for replay detection. Participants gave informed consent for research use.

## Authors

| Name | Roll number |
|---|---|
| Shahab Ahmed Khan (repository owner) | 24F-AI-139 |
| Shahzaib | 24F-AI-107 |
| Nooruddin | 24F-AI-149 |

Maintained by **Shahab Ahmed Khan** (24F-AI-139) · [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-profile>)

Course: Machine Learning Practical (AI-3202), Dawood University of Engineering and Technology, Karachi.

## License

MIT, see [LICENSE](LICENSE).
