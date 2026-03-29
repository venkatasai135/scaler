import os
import json
import time
import logging

import openai
from openenv_email_triage.env import EmailTriageEnv
from openenv_email_triage.models import Action

logging.basicConfig(level=logging.INFO)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
KEY = os.getenv("OPENAI_API_KEY")
if not KEY:
    raise RuntimeError("OPENAI_API_KEY is required")

openai.api_key = KEY
openai.api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")


def chat_action(observation):
    obs_json = {
        "task": observation.task,
        "step": observation.step,
        "remaining": observation.remaining,
        "unprocessed": observation.unprocessed,
        "inbox": [e.dict() for e in observation.inbox],
    }

    prompt = (
        "You are an assistant managing an email inbox triage task.\n"
        "Choose one action for one email in JSON.\n"
        f"Observation:\n{json.dumps(obs_json, indent=2)}\n"
        "Respond with exactly: {\"email_id\": \"...\", \"action\": \"reply|archive|forward|escalate|ignore|snooze\"}."
    )

    response = openai.ChatCompletion.create(
        model=MODEL,
        temperature=0,
        max_tokens=150,
        messages=[
            {"role": "system", "content": "You are a fast deterministic inbox classifier."},
            {"role": "user", "content": prompt},
        ],
    )

    text = response["choices"][0]["message"]["content"].strip()
    try:
        candidate = json.loads(text)
        return candidate
    except json.JSONDecodeError:
        # parse manually from key:value style
        text2 = text.replace("'", '"')
        try:
            candidate = json.loads(text2)
            return candidate
        except Exception:
            # fallback heuristic
            if observation.inbox:
                return {"email_id": observation.inbox[0].id, "action": "reply"}
            raise


def run_task(task):
    env = EmailTriageEnv(task=task, seed=42)
    obs = env.reset()
    done = False
    while not done:
        candidate = chat_action(obs)
        action = Action(email_id=candidate.get("email_id", obs.inbox[0].id), action=candidate.get("action", "reply"))
        obs, reward, done, info = env.step(action)
        if obs.unprocessed == 0:
            done = True
    score = env.grader_score()
    print(f"Task {task}: final cumulative {env.cumulative_reward:.3f}, grader score={score:.3f}")
    return score


def main():
    tasks = ["easy", "medium", "hard"]
    scores = {}
    for task in tasks:
        scores[task] = run_task(task)
        time.sleep(1)
    avg = sum(scores.values()) / len(scores)
    print("---\nBaseline scores:")
    for task, score in scores.items():
        print(f"  {task}: {score:.3f}")
    print(f"  avg: {avg:.3f}")


if __name__ == "__main__":
    main()
