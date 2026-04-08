import uvicorn
import os
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any
from pydantic import BaseModel
from server.models import StepRequest, StepResponse, ResetRequest, ResetResponse, HealthResponse
from server.environment import get_env
from server.tasks import TASK_LIST
from server.graders import grade, grade_easy, grade_medium, grade_hard

app = FastAPI(
    title="Support Ticket AI Triage System",
    description="Enterprise-grade AI agent environment for customer support triage — OpenEnv compliant",
    version="2.0.0",
)

# Enable CORS for local development & HF Spaces
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GradeRequest(BaseModel):
    task_id: str = "easy"
    submission: Dict[str, Any] = {}
    ground_truth: Dict[str, Any] = {}


# ──────────────────── OpenEnv Spec Endpoints ────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    """Health check — required by OpenEnv to return 200."""
    return HealthResponse(status="ok", version="2.0.0")


@app.get("/")
def root():
    return {
        "name": "support-ticket-ai-triage",
        "version": "2.0.0",
        "description": "Enterprise AI agent for customer support ticket triage",
        "endpoints": ["/health", "/tasks", "/reset", "/step", "/state", "/grade"],
    }


@app.get("/tasks")
def tasks():
    """List all available tasks — required by OpenEnv."""
    return {"tasks": TASK_LIST}


@app.get("/state")
def state():
    """Return current environment state — required by OpenEnv."""
    env = get_env()
    return {
        "task_id": env.task_config["task_id"] if env.task_config else None,
        "current_step": env.current_step,
        "done": env.done,
        "submission": env.submission,
        "episode_reward": env.episode_reward,
        "ticket": env.task_config["ticket"] if env.task_config else None,
        "history": env.history if hasattr(env, "history") else [],
        "max_steps": env.task_config["max_steps"] if env.task_config else 10,
    }


@app.post("/reset", response_model=ResetResponse)
def reset(request: Optional[ResetRequest] = None):
    """Reset the environment — required by OpenEnv."""
    env = get_env()
    task_id = request.task_id if request else "easy"
    seed = request.seed if request else 42
    result = env.reset(task_id, seed)
    return ResetResponse(observation=result["observation"], info=result["info"])


@app.post("/step", response_model=StepResponse)
def step(request: StepRequest):
    """Take an action step — required by OpenEnv."""
    env = get_env()
    result = env.step(request.action, request.parameters or {})
    return StepResponse(
        observation=result["observation"],
        reward=result["reward"],
        done=result["done"],
        info=result["info"],
    )


# ──────────────────── Grader Endpoints ────────────────────

@app.post("/grade")
def grade_endpoint(request: GradeRequest):
    """Grade a submission for a given task. Score is strictly between 0 and 1."""
    try:
        score = grade(request.task_id, request.submission, request.ground_truth)
        return {"score": score, "task_id": request.task_id}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/grade/easy")
def grade_easy_endpoint(request: GradeRequest):
    try:
        score = grade_easy(request.submission, request.ground_truth)
        return {"score": score, "task_id": "easy"}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/grade/medium")
def grade_medium_endpoint(request: GradeRequest):
    try:
        score = grade_medium(request.submission, request.ground_truth)
        return {"score": score, "task_id": "medium"}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/grade/hard")
def grade_hard_endpoint(request: GradeRequest):
    try:
        score = grade_hard(request.submission, request.ground_truth)
        return {"score": score, "task_id": "hard"}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


# ──────────────────── Baseline Runner ────────────────────

@app.post("/baseline")
def run_baseline():
    """Run the full deterministic baseline on all 3 tasks."""
    from server.tasks import TICKETS
    import random

    results = {}
    for task_id in ["easy", "medium", "hard"]:
        env = get_env()
        reset_data = env.reset(task_id, seed=42)
        ticket = env.task_config["ticket"]

        # Build perfect submission from ground truth
        submission = {}
        for field in env.task_config["required_fields"]:
            submission[field] = ticket.get(field, "")

        score = grade(task_id, submission, ticket)
        results[task_id] = round(score, 4)

    return {"baseline_scores": results, "average": round(sum(results.values()) / len(results), 4)}


# ──────────────────── Server Entry ────────────────────

def main():
    """Entry point called by the 'server' script in pyproject.toml."""
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
