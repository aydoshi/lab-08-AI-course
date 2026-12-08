# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Q table (11 x 11) | saved | It is the result of all the days. Illegal orders are saved as null, because JSON has no -inf. |
| Visit count of every (stock, order) pair | saved | The step size depends on it. Without it a resumed run would start the schedule again and give another table. |
| State of the shop (stock, day of the episode, demand generator) | saved with get_state() | The next demand must come from the same stream. |
| State of the agent's own generator | saved | It picks the random orders. It is a second, independent stream. |
| Stock the agent is in now | saved | It is the state for the next day. It is also checked against the stock of the shop. |
| Settings (fee, seed, alpha, half-life, epsilon, gamma) | saved | To refuse a resume with other settings, and to use the saved values when an option is not given. |
| Days trained | saved | evaluate reports the total over all sessions. |
| Format version | saved | To refuse a file the code does not know. |
| Shop parameters and legal mask | recomputed from the fee | They follow from the fee and the defaults, so there is nothing to save. |
| Greedy policy, score, optimum, regret, q_sha256 | recomputed by evaluate | They come from the table. Value iteration is quick, and a saved copy could disagree with the table. |

The program is deterministic, so I could save only the fee, the seed and the days and replay them. I do not, because replaying costs time on every resume, and it grows with all the days trained so far (3000 days took about 0.06 s per run in my compare output, so it is small here, but it grows without limit). It is also fragile: any change to the learner functions, the step rule or the version of numpy would give a different table than the first session gave. And the task says resuming must not replay the earlier days: the point is that the program remembers.

## 2. Tools and storage

| Choice | What I chose | An alternative I considered | Why |
|---|---|---|---|
| Checkpoint format | JSON, written to a temporary file and then moved with os.replace | pickle, or numpy .npz | get_state() already works with JSON and the file can be read by a person. JSON floats keep their exact value, so resume is bit for bit. pickle can run code when loaded, which is bad for a file that may be damaged. The temporary file means a crash never leaves a half-written checkpoint. |
| Command line library | argparse | click or typer | It is in the standard library, so there is nothing to install. It exits with code 2 and a usage message when an argument is missing, without a traceback. |
| Test tool | pytest | unittest | Plain assert, tmp_path for files, capsys for the output, and parametrize for many bad arguments. |
| Dependency pinning | pip with requirements.txt (exact == versions from pip freeze) | uv with uv.lock | The program needs only numpy and pytest, and pip is already there, so a stranger needs one command. uv would be one more tool to install. |
| CI | GitHub Actions, runs pytest on every push with Python 3.12 | running the tests only on my own computer | The workflow starts from a clean machine, so it shows if requirements.txt is missing something that only my computer has. It also runs on Linux while I work on Windows. |

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | Exit code 1, message "checkpoint not found" on stderr, no traceback, --out not written | test_missing_checkpoint |
| Checkpoint truncated | The same, for train --resume and for evaluate | test_truncated_checkpoint |
| Unknown format version | The same | test_unknown_format_version |
| Required part of the checkpoint missing | The same | test_checkpoint_without_q_table |
| Argument out of range (alpha, epsilon, half-life, fee, seed, days) | The same, with a message that names the argument | test_argument_out_of_range, test_days_zero |
| Required argument missing | argparse prints usage, exit code 2, no traceback | test_missing_argument |
| Resume with another seed or another epsilon | The same as above, and --out is not written | test_resume_with_other_seed, test_resume_with_other_epsilon |
| compare with fewer than 2 seeds | Exit code 1 with a message | test_compare_needs_two_seeds |

A failure my program does not handle: Ctrl+C during a long training run. KeyboardInterrupt is not caught, so Python prints a traceback, and all days of that session are lost, because the checkpoint is written only at the end. Handling it would need two things: catching KeyboardInterrupt in main, and saving the checkpoint every some number of days, so little is lost.

## 4. AI-use declaration

I used Claude (Anthropic) in this assignment for these things:

- It explained the task and the checkpoint idea in simple words, and gave me step-by-step instructions for PowerShell, git and GitHub.
- It wrote the first version of shoplearn/trainer.py, shoplearn/cli.py, the tests (tests/test_train.py and tests/test_cli.py), pytest.ini, the CI workflow, the README and a draft of this file, after I showed it the contract of the lab and the code of lab08_core.py. It could not run the code, so I ran the tests and the commands myself and sent it the output.
- The three functions in shoplearn/learners.py are from my Lab 07. Claude only removed the docstrings and empty lines.

I ran every command, made every commit, and read the code.