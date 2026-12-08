# shoplearn

A Q-learning agent for the Lecture 11.1 shop that remembers what it learned. It trains, saves a checkpoint, continues from that checkpoint in a later session and gives exactly the same table as one long run. Discount factor gamma = 0.95 everywhere.

## Setup

Python 3.12 is needed.

```
git clone https://github.com/aydoshi/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux and macOS activate with `source .venv/bin/activate` instead.

## Run the tests

```
python -m pytest -q
```

## Train, resume, evaluate

Train 500 days with a delivery fee of 100 tenge and seed 0, and save the checkpoint:

```
python -m shoplearn train --fee 100 --days 500 --seed 0 --out a.ckpt
```

Continue for 500 more days. The result is the same, bit for bit, as training 1000 days in one go. `--fee` and `--seed` must match the checkpoint:

```
python -m shoplearn train --fee 100 --days 500 --seed 0 --resume a.ckpt --out b.ckpt
```

Evaluate the checkpoint. It prints one JSON object with days_trained, fee, seed, score, optimum, regret, policy and q_sha256:

```
python -m shoplearn evaluate b.ckpt
```

Compare the three routes (order-up-to sweep, value iteration, Q-learning) with 3000 days for Q-learning and 3 seeds. It prints one JSON object:

```
python -m shoplearn compare --fee 100 --days 3000 --n-seeds 3
```

## Options of train

| option | meaning | allowed |
|---|---|---|
| --fee | delivery fee | integer >= 0 |
| --days | days to train in this run | integer >= 1 |
| --seed | seed of the run | integer >= 0 |
| --out | file to write | any path |
| --resume | checkpoint to continue from | existing file |
| --alpha | first step size, default 0.5 | in (0, 1] |
| --half-life | step size half-life in visits, default 50 | > 0, inf allowed |
| --epsilon | exploration, default 0.2 | in [0, 1] |

With --resume, --alpha, --half-life and --epsilon are optional: the saved values apply, and a value you give must match them.

## What the checkpoint holds

A JSON file with the format version, the settings, the days trained, the Q table, the visit counts of every (stock, order) pair, the state of the shop (stock, day and the demand generator) and the state of the agent's own generator. This is why a resumed run continues the same sequence and does not replay old days.

## Errors

A missing or damaged checkpoint, an argument outside its range, or settings that do not match the checkpoint make the program stop with a non-zero exit code and a short message on standard error. No traceback is shown and the output file is not written.

## Layout

- `lab08_core.py`: the shop and the routes (supplied, unchanged)
- `shoplearn/learners.py`: bellman_backup, epsilon_greedy, q_update
- `shoplearn/trainer.py`: training, saving and loading
- `shoplearn/cli.py`: the commands
- `tests/`: tests, mostly for the part that remembers
- `.github/workflows/tests.yml`: runs the tests on every push