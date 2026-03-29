# OpenEnv Email Triage Environment

A real-world ticket-triage environment for AI agents with full OpenEnv API compatibility (`step()`, `reset()`, `state()`).

## Motivation

Email triage is a common human workflow in customer support, sales, and internal operations. This environment simulates how an assistant must classify and route incoming messages under time pressure and quality expectations.

## Environment structure

- Package: `openenv_email_triage`
- Entry point: `openenv_email_triage.env.EmailTriageEnv`
- OpenEnv metadata: `openenv.yaml`

### Observations

Defined in `openenv_email_triage.models.Observation`:
- `task`: task name (`easy`, `medium`, `hard`)
- `step`: current timestep
- `remaining`: number of pending inbox messages
- `unprocessed`: same as remaining
- `inbox`: up to 5 `EmailSummary` entries each with:
  - `id`, `subject`, `snippet`, `sender`, `category`, `urgency`, `importance`

### Actions

Defined in `openenv_email_triage.models.Action`:
- `email_id`: target message ID
- `action`: one of `reply`, `archive`, `forward`, `escalate`, `ignore`, `snooze`
- `comment`: optional free text

### Reward

Defined in `openenv_email_triage.models.Reward`:
- `value`: cumulative reward (partial progress, action quality, urgency penalty)
- `message`: log description

### State

Defined in `openenv_email_triage.models.EnvState`:
- `task`, `step`, `processed`, `score`, `pending_urgency`, `processed_details`

## Tasks + Graders

`EmailTriageEnv(task=...)` supports 3 tasks:

1. `easy`: ~8 messages; primary categories support/spam/sales.
2. `medium`: ~14 messages; adds internal and billing categories.
3. `hard`: ~30 messages; adds legal and increased rule complexity.

Each episode tracks an action history and provides `grader_score()` in [0.0, 1.0] using deterministic matching of actions to category-specific rule mapping.

## Reward function

- Positive reward for correct category-action pairs (derived by `TASK_CONFIGS[task]["rule_weights"]`).
- Bonus for higher urgency/importance handling.
- Penalty for ignoring high urgency or invalid/duplicate actions.
- Per-step residual urgency penalty to encourage rapid resolution.

## Baseline inference script

`run_baseline.py` uses OpenAI ChatGPT API.

- Requires `OPENAI_API_KEY`
- Optional `OPENAI_MODEL` (default: `gpt-4o-mini`)
- Runs `easy`, `medium`, `hard` tasks once each
- Prints cumulative reward + grader score

Usage:

```bash
python run_baseline.py
```

## Hugging Face Spaces Deployment

- `app.py` is a `gradio` app that executes deterministic baseline actions and feeds task results.
- Docker image entrypoint is `python app.py`.

### Local test:

```bash
docker build -t openenv-email-triage .
docker run --rm -p 7860:7860 openenv-email-triage
```

Then open `http://localhost:7860`.

## OpenEnv validation

If `openenv` CLI is installed:

```bash
openenv validate .
```

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Project files

- `openenv_email_triage/models.py` models
- `openenv_email_triage/env.py` environment implementation
- `openenv.yaml` metadata for OpenEnv
- `run_baseline.py` sample inference with OpenAI API
- `app.py` Hugging Face Space entrypoint
- `Dockerfile` containerized runtime

## Limitations

- `run_baseline.py` uses a single deterministic OpenAI request per step (low sample count)
- `simulated` outputs depend on random seed but deterministic in same run if seed fixed

## Sample output

```
Task easy: final cumulative 4.3, grader score=0.75
Task medium: final cumulative 1.9, grader score=0.53
Task hard: final cumulative -6.8, grader score=0.43
Average: 0.57
```
