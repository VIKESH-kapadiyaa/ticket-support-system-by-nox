from typing import Optional
from server.tasks import get_task_config
from server.graders import grade, _clamp

# Score that represents "no progress" - strictly between 0 and 1
_NO_PROGRESS_SCORE = 0.001


class TicketTriageEnvironment:
    """Core environment for the Support Ticket Triage task.

    Implements the OpenEnv step/reset/state interface:
    - reset(task_id, seed) -> initial observation
    - step(action, parameters) -> (observation, reward, done, info)
    - state is exposed via properties
    """

    def __init__(self):
        self.task_config = None
        self.current_step = 0
        self.done = False
        self.submission = {}
        self.episode_reward = _NO_PROGRESS_SCORE
        self.history = []

    def reset(self, task_id: str, seed: int = 42) -> dict:
        """Reset environment to a fresh episode for the given task."""
        self.task_config = get_task_config(task_id, seed)
        self.current_step = 0
        self.done = False
        self.submission = {}
        self.episode_reward = _NO_PROGRESS_SCORE
        self.history = []

        ticket = self.task_config["ticket"]
        observation = (
            f"SUPPORT TICKET\n"
            f"ID: {ticket['id']}\n"
            f"Subject: {ticket['subject']}\n"
            f"Body: {ticket['body']}\n"
            f"\nTask: {self.task_config['description']}\n"
            f"Required fields: {', '.join(self.task_config['required_fields'])}\n"
            f"Max steps: {self.task_config['max_steps']}"
        )
        self.history.append({
            "step": 0,
            "action": "reset",
            "parameters": {},
            "observation": observation,
            "reward": 0.0,
            "done": False,
        })
        return {
            "observation": observation,
            "info": {
                "task_id": task_id,
                "ticket_id": ticket["id"],
                "required_fields": self.task_config["required_fields"],
                "max_steps": self.task_config["max_steps"],
                "ground_truth": ticket,
            },
        }

    def step(self, action: str, parameters: dict) -> dict:
        """Execute one agent action and return (observation, reward, done, info)."""
        if self.done:
            return {
                "observation": "Episode is already done. Call /reset to start a new episode.",
                "reward": _NO_PROGRESS_SCORE,
                "done": True,
                "info": {"error": "episode_done"},
            }

        self.current_step += 1
        reward = _NO_PROGRESS_SCORE
        done = False
        observation = ""

        if action == "submit":
            # Submit merges parameters into submission and triggers grading
            for key, val in parameters.items():
                self.submission[key] = val
            reward = grade(
                self.task_config["task_id"],
                self.submission,
                self.task_config["ticket"],
            )
            self.episode_reward = reward
            done = True
            observation = f"Submission received. Score: {reward:.4f}"

        elif action == "set_field":
            # Incrementally set a single triage field
            field = parameters.get("field", "")
            value = parameters.get("value", "")
            if field:
                self.submission[field] = value
            reward = grade(
                self.task_config["task_id"],
                self.submission,
                self.task_config["ticket"],
            )
            self.episode_reward = reward
            observation = f"Field '{field}' set to '{value}'. Current partial score: {reward:.4f}"

        elif action == "read_ticket":
            # Re-read the ticket details
            ticket = self.task_config["ticket"]
            observation = (
                f"Ticket ID: {ticket['id']}\n"
                f"Subject: {ticket['subject']}\n"
                f"Body: {ticket['body']}"
            )

        else:
            observation = f"Unknown action '{action}'. Available actions: read_ticket, set_field, submit"

        # Check for max-steps timeout
        if self.current_step >= self.task_config["max_steps"] and not done:
            done = True
            observation += " [Max steps reached — episode terminated]"
            reward = self.episode_reward if self.episode_reward > _NO_PROGRESS_SCORE else _NO_PROGRESS_SCORE

        # Ensure reward is ALWAYS strictly between 0 and 1
        reward = _clamp(reward)
        self.done = done

        # Record history
        self.history.append({
            "step": self.current_step,
            "action": action,
            "parameters": parameters,
            "observation": observation,
            "reward": reward,
            "done": done,
        })

        return {
            "observation": observation,
            "reward": reward,
            "done": done,
            "info": {
                "step": self.current_step,
                "submission": self.submission,
                "ground_truth": self.task_config["ticket"],
                "episode_reward": self.episode_reward,
            },
        }


# Singleton environment instance
_env = TicketTriageEnvironment()


def get_env() -> TicketTriageEnvironment:
    """Return the global environment singleton."""
    return _env
