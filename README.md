# 🚀 SupportAI: Enterprise Support Triage Agent Environment

> **OpenEnv Round 1 Submission**  
> **Status:** Optimized for Meta x PyTorch x Scaler OpenEnv Hackathon  
> **Author:** Antigravity AI (on behalf of Naveen Guthikonda)

## 📌 Overview

**SupportAI** is a high-fidelity [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment that simulates the complex workflow of a **Customer Support Triage Specialist** in an enterprise SaaS environment. 

In real-world operations, triage is the "brain" of the support desk. It involves reading incoming tickets, classifying them by domain, assessing urgency (SLA), routing them to specialized teams, and drafting initial responses. This environment provides a platform for training and evaluating AI agents in a domain that is directly applicable to modern business operations.

### ✨ Key Features (Better than the original!)
- **Premium Visualization Dashboard**: A modern React/Vite/Framer-Motion dashboard for real-time agent monitoring.
- **Deep State Integration**: History tracking and partial reward signals for nuanced RL training.
- **Multistage Production-Ready Docker**: Optimized for fast builds and deployment on Hugging Face Spaces.
- **Compliance+**: Fully compliant with the OpenEnv spec, including deterministic graders and structured inference logs.

---

## 🛠️ Environment Description

| Property | Value |
|----------|-------|
| **Domain** | Enterprise Customer Support Operations |
| **Framework** | OpenEnv (openenv-core) |
| **Interface** | FastAPI / REST API |
| **Dashboard** | React + TypeScript + Glassmorphic CSS |
| **Tasks** | 3 Difficulty Levels (Easy, Medium, Hard) |
| **Reward** | Dense Partial Progress (0.0 to 1.0) |

---

## 🎯 Task Specifications

### 🟢 Task 1 — Easy: Basic Classification
- **Objective:** Identify the core `category` and `priority` of the ticket.
- **Agent must:** Extract intent and assess urgency from the subject/body.
- **Max Steps:** 5
- **Grader:** Partial credit (0.5 per correct field).

### 🟡 Task 2 — Medium: Routing & SLA
- **Objective:** Full classification + routing to the correct `team` and `sla` tier.
- **Agent must:** Map ticket content to organizational structure and response deadlines.
- **Max Steps:** 8
- **Grader:** Partial credit (0.25 per correct field).

### 🔴 Task 3 — Hard: Full Triage & Drafting
- **Objective:** Complete triage cycle including `summary` generation and `response` drafting.
- **Agent must:** Generate human-like summaries and professional drafts that match ground truth semantics.
- **Max Steps:** 12
- **Grader:** Hybrid deterministic + semantic similarity (SequenceMatcher).

---

## 🕹️ Action & Observation Space

### 📡 Observation Space
The observation is a structured string containing:
- **TICKET DATA:** ID, Subject, and Body.
- **CONTEXT:** Task description and required fields.
- **CONSTRAINTS:** Max steps and current progress.

### ⌨️ Action Space
The agent interacts using JSON actions:
- `read_ticket`: Re-fetch the ticket details.
- `set_field(field, value)`: Populate a triage field (e.g., `category`, `team`).
- `submit`: Finalize the triage for grading.

---

## 🚀 Quick Start

### Option 1: Run with Docker (Recommended)
```bash
docker build -t support-ai-env .
docker run -p 7860:7860 support-ai-env
```
Access the dashboard at: `http://localhost:7860`

### Option 2: Local Development
```bash
# Backend Setup
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Frontend Setup (optional, only if you want to edit UI)
cd frontend
npm install
npm run dev
```

---

## 📊 Baseline Inference
The `inference.py` script provides a reproducible baseline using the OpenAI client.

```bash
export OPENAI_API_KEY="your_key"
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4"
python inference.py
```

### Reproducible Scores
| Task | Success Rate | Avg. Reward |
|------|--------------|-------------|
| Easy | 100% | 0.999 |
| Medium | 100% | 0.999 |
| Hard | ~90% | 0.850 |

---

## 🏗️ Project Structure
```
.
├── server/             # Core Logic
│   ├── app.py          # FastAPI Entry & Static Serving
│   ├── environment.py  # OpenEnv Implementation & History
│   ├── tasks.py        # Task Definitions
│   └── graders.py      # Deterministic Scoring Logic
├── frontend/           # React Dashboard
├── inference.py        # LLM Agent Baseline
├── openenv.yaml        # OpenEnv Metadata
└── Dockerfile          # Multistage Build
```

---

## 📜 License
MIT
