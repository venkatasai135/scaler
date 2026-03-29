from __future__ import annotations
from typing import Literal, List, Optional, Dict
from pydantic import BaseModel, Field


class EmailSummary(BaseModel):
    id: str
    subject: str
    snippet: str
    sender: str
    category: Literal["support", "sales", "internal", "spam", "billing", "legal"]
    urgency: int = Field(..., ge=1, le=5)
    importance: int = Field(..., ge=1, le=5)


class Observation(BaseModel):
    task: str
    step: int
    remaining: int
    unprocessed: int
    inbox: List[EmailSummary]


class Action(BaseModel):
    email_id: str
    action: Literal["reply", "archive", "forward", "escalate", "ignore", "snooze"]
    comment: Optional[str] = None


class Reward(BaseModel):
    value: float
    message: Optional[str] = None


class EnvState(BaseModel):
    task: str
    step: int
    processed: int
    score: float
    pending_urgency: float
    processed_details: Dict[str, Action]
