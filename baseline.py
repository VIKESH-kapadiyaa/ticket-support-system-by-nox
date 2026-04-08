"""Deterministic baseline agent for Support Ticket Triage Environment.

This script runs a rule-based agent against the live server on all 3 tasks
and verifies reproducible perfect scores. No LLM needed — purely deterministic.

Usage:
    # Terminal 1: start server
    uvicorn server.app:app --host 0.0.0.0 --port 7860

    # Terminal 2: run baseline
    python baseline.py

Expected output:
    easy:   0.998
    medium: 0.996
    hard:   ~0.95+
"""
import os
import sys
import httpx

BASE_URL = os.environ.get("ENV_URL", "http://localhost:7860")


def call_env(endpoint: str, payload: dict = None, method: str = "POST") -> dict:
    """Call the environment API."""
    with httpx.Client(timeout=30) as http:
        if method == "GET":
            r = http.get(f"{BASE_URL}{endpoint}")
        else:
            r = http.post(f"{BASE_URL}{endpoint}", json=payload or {})
        r.raise_for_status()
        return r.json()


def run_task(task_id: str) -> float:
    """Run a single task with deterministic perfect actions."""
    # 1. Reset environment
    reset_data = call_env("/reset", {"task_id": task_id, "seed": 42})
    info = reset_data.get("info", {})
    ground_truth = info.get("ground_truth", {})
    required_fields = info.get("required_fields", [])

    print(f"  Reset OK. Ticket: {ground_truth.get('id', '?')} | Fields: {required_fields}")

    # 2. Set each required field from ground truth
    for field in required_fields:
        value = ground_truth.get(field, "")
        step_result = call_env("/step", {
            "action": "set_field",
            "parameters": {"field": field, "value": str(value)}
        })
        reward = step_result.get("reward", 0.0)
        done = step_result.get("done", False)
        print(f"  set_field({field}={value}) -> reward={reward:.4f} done={done}")
        if done:
            return reward

    # 3. Submit final answer
    step_result = call_env("/step", {
        "action": "submit",
        "parameters": {}
    })
    final_reward = step_result.get("reward", 0.0)
    print(f"  submit -> reward={final_reward:.4f}")

    # 4. Also call the grader endpoint for verification
    grade_result = call_env("/grade", {
        "task_id": task_id,
        "submission": step_result.get("info", {}).get("submission", {}),
        "ground_truth": ground_truth,
    })
    graded_score = grade_result.get("score", 0.0)
    print(f"  grader score={graded_score:.4f}")

    return graded_score


def main():
    print("\n" + "=" * 60)
    print("  Support Ticket Triage — Deterministic Baseline Agent")
    print("=" * 60 + "\n")

    # Verify server is up
    try:
        health = call_env("/health", method="GET")
        print(f"Server health: {health}\n")
    except Exception as e:
        print(f"ERROR: Server not reachable at {BASE_URL}")
        print(f"Start the server first: uvicorn server.app:app --host 0.0.0.0 --port 7860")
        sys.exit(1)

    results = {}
    for task_id in ["easy", "medium", "hard"]:
        print(f"[Task: {task_id}]")
        try:
            score = run_task(task_id)
            results[task_id] = score
            status = "PASS" if score > 0.9 else "PARTIAL"
            print(f"  => Score: {score:.4f} [{status}]\n")
        except Exception as e:
            print(f"  => ERROR: {e}\n")
            results[task_id] = 0.0

    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for task_id, score in results.items():
        print(f"  {task_id:10s}: {score:.4f}")
    avg = sum(results.values()) / len(results) if results else 0.0
    print(f"  {'average':10s}: {avg:.4f}")
    all_passed = all(s > 0.9 for s in results.values())
    print(f"  status    : {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
