from __future__ import annotations
import random
from typing import Tuple, Dict, Any, List
from pydantic import BaseModel

from openenv_email_triage.models import Observation, Action, Reward, EnvState, EmailSummary


TASK_CONFIGS = {
    "easy": {
        "size": 8,
        "categories": ["support", "spam", "sales"],
        "rule_weights": {
            "support": {"reply": 1.0, "archive": 0.0, "escalate": 0.2, "ignore": -0.5, "forward": 0.4, "snooze": 0.1},
            "spam": {"archive": 1.0, "ignore": 0.5, "reply": -1.0, "forward": -0.5, "escalate": -1.0, "snooze": 0.0},
            "sales": {"reply": 0.8, "archive": 0.0, "forward": 0.5, "escalate": 0.0, "ignore": -0.4, "snooze": 0.1},
        },
        "max_steps": 20,
        "task_description": "Resolve support, archive spam, respond to sales leads."
    },
    "medium": {
        "size": 14,
        "categories": ["support", "spam", "sales", "internal", "billing"],
        "rule_weights": {
            "support": {"reply": 1.0, "escalate": 0.8, "archive": 0.0, "ignore": -0.75, "forward": 0.4, "snooze": 0.2},
            "spam": {"archive": 1.0, "ignore": 0.6, "reply": -1.2, "forward": -0.5, "escalate": -1.0, "snooze": 0.0},
            "sales": {"reply": 0.9, "archive": 0.0, "forward": 0.6, "escalate": 0.0, "ignore": -0.6, "snooze": 0.1},
            "internal": {"forward": 0.9, "reply": 0.4, "escalate": 0.6, "archive": -0.2, "ignore": -1.0, "snooze": 0.2},
            "billing": {"reply": 0.8, "escalate": 0.7, "archive": 0.0, "ignore": -0.8, "forward": 0.3, "snooze": 0.0},
        },
        "max_steps": 40,
        "task_description": "Add internal/billing plus support/sales/spam and prioritize urgency."
    },
    "hard": {
        "size": 30,
        "categories": ["support", "spam", "sales", "internal", "billing", "legal"],
        "rule_weights": {
            "support": {"reply": 1.0, "escalate": 0.9, "archive": 0.0, "ignore": -1.0, "forward": 0.5, "snooze": 0.2},
            "spam": {"archive": 1.0, "ignore": 0.6, "reply": -1.5, "forward": -0.7, "escalate": -1.0, "snooze": 0.0},
            "sales": {"reply": 1.0, "archive": -0.1, "forward": 0.7, "escalate": 0.0, "ignore": -0.7, "snooze": 0.0},
            "internal": {"forward": 1.0, "reply": 0.5, "escalate": 0.9, "archive": -0.4, "ignore": -1.0, "snooze": 0.2},
            "billing": {"reply": 0.9, "escalate": 1.0, "archive": -0.2, "ignore": -1.2, "forward": 0.4, "snooze": 0.0},
            "legal": {"escalate": 1.0, "reply": 0.2, "archive": -1.0, "ignore": -2.0, "forward": 0.6, "snooze": 0.0},
        },
        "max_steps": 80,
        "task_description": "Full enterprise inbox: 30 messages with nuanced business rules and urgency decay."
    }
}


LOCK_STEP_FAILURE_PENALTY = -0.75


def _build_email(email_id: int, category: str) -> EmailSummary:
    subj = {
        "support": "Trouble logging in",
        "spam": "You won a prize!",
        "sales": "Potential partnership interest",
        "internal": "Quarterly planning meeting",
        "billing": "Invoice overdue",
        "legal": "Contract terms update",
    }.get(category, "Update on your request")

    snippet = {
        "support": "I cannot access my account despite correct password.",
        "spam": "Claim your free gift card now.",
        "sales": "We’d love to discuss how your product fits our team.",
        "internal": "Please align your deliverables with the new timeline.",
        "billing": "Reminder: invoice #12345 is overdue.",
        "legal": "Please review the updated compliance clause.",
    }.get(category, "General update")

    return EmailSummary(
        id=f"email-{category}-{email_id}",
        subject=subj,
        snippet=snippet,
        sender={
            "support": "customer@example.com",
            "spam": "marketing@spam.io",
            "sales": "lead@company.com",
            "internal": "teammate@company.com",
            "billing": "finance@vendor.com",
            "legal": "legal@vendor.com",
        }[category],
        category=category,
        urgency=random.randint(1, 5),
        importance=random.randint(1, 5),
    )


class EmailTriageEnv:
    """OpenEnv-compliant environment for email triage simulation."""

    def __init__(self, task: str = "easy", seed: int = 0):
        if task not in TASK_CONFIGS:
            raise ValueError(f"Unknown task `{task}`; valid tasks: {list(TASK_CONFIGS.keys())}")
        self.task = task
        self.rng = random.Random(seed)
        self.config = TASK_CONFIGS[task]
        self.max_steps = self.config["max_steps"]
        self._reset_internal(seed)

    def _reset_internal(self, seed: int = 0):
        self.rng.seed(seed)
        size = self.config["size"]
        cats = self.config["categories"]
        self.emails = []
        for i in range(size):
            category = self.rng.choice(cats)
            self.emails.append(_build_email(i + 1, category))

        self.pending = {e.id: e for e in self.emails}
        self.history: List[Dict[str, Any]] = []
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.done = False

    def reset(self) -> Observation:
        self._reset_internal(self.rng.randint(0, 10_000_000))
        return self.state_to_observation()

    def state_to_observation(self) -> Observation:
        inbox = list(self.pending.values())
        # Round robin offer top 5 for large inboxes.
        if len(inbox) > 5:
            inbox = inbox[:5]
        return Observation(
            task=self.task,
            step=self.step_count,
            remaining=len(self.pending),
            unprocessed=len(self.pending),
            inbox=inbox,
        )

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, dict]:
        if self.done:
            raise RuntimeError("step() called after done=True")

        self.step_count += 1

        if action.email_id not in self.pending:
            reward_value = LOCK_STEP_FAILURE_PENALTY
            msg = f"Email ID {action.email_id} invalid or already processed"
            reward = Reward(value=reward_value, message=msg)
            self.cumulative_reward += reward_value
            # no changes to pendings
        else:
            email = self.pending[action.email_id]
            if action.action not in self.config["rule_weights"][email.category]:
                reward_value = -1.0
                msg = f"Invalid action {action.action} for category {email.category}."
            else:
                base = self.config["rule_weights"][email.category][action.action]
                urgency_bonus = (email.urgency / 5.0) * 0.4
                importance_bonus = (email.importance / 5.0) * 0.4
                # penalize ignoring or snoozing high urgency
                if action.action in ["ignore", "snooze"] and email.urgency >= 4:
                    base -= 0.8
                reward_value = base + urgency_bonus * 0.5 + importance_bonus * 0.3
                msg = f"Action {action.action} on {email.id} ({email.category}) produced {reward_value:.3f}."
            self.cumulative_reward += reward_value
            del self.pending[action.email_id]

        # time-decay penalty for unprocessed urgencies
        urgency_pen = -0.01 * sum([e.urgency for e in self.pending.values()])
        self.cumulative_reward += urgency_pen

        self.history.append({
            "step": self.step_count,
            "action": action.dict(),
            "reward": reward_value,
            "pending": len(self.pending),
            "urgency_penalty": urgency_pen,
        })

        done = self.step_count >= self.max_steps or len(self.pending) == 0
        self.done = done

        # If too many negative actions (destructive / loops) add terminal penalty
        if self.step_count >= self.max_steps and len(self.pending) > 0:
            self.cumulative_reward -= 2.0

        observation = self.state_to_observation()
        reward = Reward(value=self.cumulative_reward, message=msg)
        info = {
            "step_reward": reward_value,
            "cumulative_reward": self.cumulative_reward,
            "remaining": len(self.pending),
            "done": done,
        }

        return observation, reward, done, info

    def state(self) -> EnvState:
        pending_urgency = sum([e.urgency for e in self.pending.values()])
        return EnvState(
            task=self.task,
            step=self.step_count,
            processed=len(self.emails) - len(self.pending),
            score=self.cumulative_reward,
            pending_urgency=pending_urgency,
            processed_details={}
        )

    def grader_score(self) -> float:
        """Deterministic 0.0-1.0 grader per task, derived from action history correctness."""
        if len(self.history) == 0:
            return 0.0

        total = len(self.emails)
        correct = 0.0

        for entry in self.history:
            a = entry["action"]
            email_id = a["email_id"]
            action_name = a["action"]
            category = email_id.split("-")[1] if "-" in email_id else None
            if category not in self.config["rule_weights"]:
                continue
            best_action = max(self.config["rule_weights"][category], key=self.config["rule_weights"][category].get)
            if action_name == best_action:
                correct += 1
            elif self.config["rule_weights"][category].get(action_name, -10) > 0:
                correct += 0.6
            else:
                correct += 0.0

        score = min(1.0, max(0.0, correct / total))
        return score


def validate_task(task: str):
    if task not in TASK_CONFIGS:
        return False, f"task {task} not known"
    cfg = TASK_CONFIGS[task]
    if "rule_weights" not in cfg or "size" not in cfg:
        return False, "invalid config"
    return True, "ok"
