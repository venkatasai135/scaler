import gradio as gr
from openenv_email_triage.env import EmailTriageEnv
from openenv_email_triage.models import Action


def simulate(task):
    env = EmailTriageEnv(task=task, seed=2026)
    obs = env.reset()
    history = []
    while not env.done:
        # baseline oracle: pick highest urgency from inbox, choose a safe action
        if len(obs.inbox) == 0:
            break
        candidate = sorted(obs.inbox, key=lambda e: (e.urgency, e.importance), reverse=True)[0]
        if candidate.category == "spam":
            act = "archive"
        elif candidate.category == "legal":
            act = "escalate"
        elif candidate.category == "support":
            act = "reply"
        elif candidate.category == "sales":
            act = "reply"
        elif candidate.category == "internal":
            act = "forward"
        elif candidate.category == "billing":
            act = "reply"
        else:
            act = "ignore"

        action = Action(email_id=candidate.id, action=act)
        obs, reward, done, info = env.step(action)
        history.append(f"{action.email_id}:{action.action}->{info['step_reward']:.2f}")

    grade = env.grader_score()
    return "\n".join(history), f"Final score: {grade:.3f} (cum reward {env.cumulative_reward:.3f})"


demo = gr.Interface(
    fn=simulate,
    inputs=gr.Dropdown(choices=["easy", "medium", "hard"], value="easy", label="Task"),
    outputs=[gr.Textbox(label="Action history"), gr.Textbox(label="Score")],
    title="OpenEnv Email Triage Environment",
    description="Simulates triage with non-game real-world reward signals."
)

demo.launch(server_name="0.0.0.0", server_port=7860)
