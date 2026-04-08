"""LLM-powered inference script for Support Ticket Triage Environment.

Uses the OpenAI client (compatible with HuggingFace router) to solve
all 3 triage tasks and emits the REQUIRED structured stdout logs:
  [START], [STEP], [END]

Required environment variables:
  API_BASE_URL   — LLM API endpoint (default: https://router.huggingface.co/v1)
  MODEL_NAME     — Model identifier (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       — HuggingFace / API key
  OPENAI_API_KEY — Alternative to HF_TOKEN
  ENV_URL        — Environment URL (default: http://localhost:7860)
  TASK_ID        — Which task to run (default: easy)
  SEED           — Random seed (default: 42)
"""
import os
import json
import sys
import httpx
from openai import OpenAI

# ─── Configuration ───
ENV_URL = os.environ.get("ENV_URL", "http://localhost:7860")
OPENAI_API_KEY = os.environ.get("HF_TOKEN", "") or os.environ.get("OPENAI_API_KEY", "")
API_BASE_URL = os.environ.get("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_ID = os.environ.get("TASK_ID", "easy")
SEED = int(os.environ.get("SEED", "42"))

# Initialize OpenAI-compatible client
client = OpenAI(api_key=OPENAI_API_KEY, base_url=API_BASE_URL)

# ─── System Prompt ───
SYSTEM_PROMPT = """You are an expert customer support triage agent. You analyze support tickets and take actions to triage them correctly.

You will receive an observation describing a support ticket. You must return a JSON action.

Available actions:
1. {"action": "read_ticket", "parameters": {}} — Re-read the ticket details
2. {"action": "set_field", "parameters": {"field": "<field_name>", "value": "<value>"}} — Set a triage field
3. {"action": "submit", "parameters": {"<field>": "<value>", ...}} — Submit all fields at once for grading

Valid field names and values:
- category: authentication, billing, bug, how-to, integration
- priority: low, medium, high, critical
- team: identity, finance, mobile, support, integrations
- sla: P1, P2, P3
- summary: A concise 1-line summary of the ticket
- response: A professional customer-facing response

Strategy:
1. Read the ticket observation carefully
2. Identify what fields are required from the task description
3. Submit all required fields at once using the "submit" action

IMPORTANT: Always respond with valid JSON only. No markdown, no explanation."""


def call_env(endpoint: str, payload: dict) -> dict:
    """Call the environment server API."""
    try:
        with httpx.Client(timeout=60) as http:
            response = http.post(f"{ENV_URL}{endpoint}", json=payload)
            response.raise_for_status()
            return response.json()
    except Exception as e:
        print(f"[DEBUG] Env call error on {endpoint}: {e}", file=sys.stderr)
        return {"observation": "error", "reward": 0.001, "done": True, "info": {"error": str(e)}}


def call_grade(task_id: str, submission: dict, ground_truth: dict) -> float:
    """Call the /grade endpoint and return a clamped score."""
    try:
        with httpx.Client(timeout=60) as http:
            payload = {
                "task_id": task_id,
                "submission": submission,
                "ground_truth": ground_truth,
            }
            response = http.post(f"{ENV_URL}/grade", json=payload)
            response.raise_for_status()
            data = response.json()
            score = float(data.get("score", 0.001))
            return max(0.001, min(0.999, score))
    except Exception as e:
        print(f"[DEBUG] Grade call error: {e}", file=sys.stderr)
        return 0.001


def agent_step(observation: str, task_id: str, step_num: int, info: dict) -> dict:
    """Ask the LLM to decide what action to take."""
    required_fields = info.get("required_fields", [])
    user_content = (
        f"Step {step_num}.\n"
        f"Task ID: {task_id}\n"
        f"Required fields: {', '.join(required_fields)}\n\n"
        f"Observation:\n{observation}\n\n"
        f"Respond with a single JSON action."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
        )
        raw = completion.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
        return json.loads(raw)
    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", file=sys.stderr)
        # Fallback: try to submit with empty params
        return {"action": "read_ticket", "parameters": {}}


def main():
    # ═══════ REQUIRED START FORMAT ═══════
    print(f"[START] task={TASK_ID} env=support-ticket-triage model={MODEL}")
    sys.stdout.flush()

    rewards = []
    step_count = 0
    score = 0.001
    submission = {}
    ground_truth = {}

    try:
        # 1. Reset environment
        reset_result = call_env("/reset", {"task_id": TASK_ID, "seed": SEED})
        observation = reset_result.get("observation", "")
        info = reset_result.get("info", {})
        ground_truth = info.get("ground_truth", {})
        max_steps = info.get("max_steps", 10)

        # 2. Agent step loop
        for step in range(1, max_steps + 1):
            step_count = step

            # Get LLM decision
            action_dict = agent_step(observation, TASK_ID, step, info)
            action_name = action_dict.get("action", "read_ticket")
            action_params = action_dict.get("parameters", {})

            # Execute the action
            step_result = call_env("/step", {
                "action": action_name,
                "parameters": action_params,
            })

            observation = step_result.get("observation", "")
            reward = float(step_result.get("reward", 0.001))
            done = step_result.get("done", False)

            # Extract info
            info_data = step_result.get("info")
            error_msg = "null"
            if isinstance(info_data, dict):
                error_msg = info_data.get("error", "null") or "null"
                if info_data.get("submission"):
                    submission = info_data["submission"]
                if info_data.get("ground_truth"):
                    ground_truth = info_data["ground_truth"]

            # Clamp reward
            reward = max(0.001, min(0.999, reward))
            rewards.append(reward)

            # ═══════ REQUIRED STEP FORMAT ═══════
            print(f"[STEP] step={step} action={action_name} reward={reward:.4f} done={str(done).lower()} error={error_msg}")
            sys.stdout.flush()

            if done:
                break

        # 3. Get final grade
        if submission and ground_truth:
            score = call_grade(TASK_ID, submission, ground_truth)
        elif rewards:
            score = max(0.001, min(0.999, rewards[-1]))
        else:
            score = 0.001

    except Exception as e:
        print(f"[DEBUG] Main loop error: {e}", file=sys.stderr)

    finally:
        # Ensure score is strictly between 0 and 1
        score = max(0.001, min(0.999, float(score)))
        success = score > 0.5
        rewards_str = ",".join([f"{r:.4f}" for r in rewards]) if rewards else "0.0010"

        # ═══════ REQUIRED END FORMAT ═══════
        print(f"[END] success={str(success).lower()} steps={step_count} score={score:.4f} rewards={rewards_str}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
