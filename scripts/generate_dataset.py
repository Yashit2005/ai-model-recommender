"""
Synthetic historical interaction log generator for COMPASS.

Why synthetic: reproducing a real multi-provider LLM benchmark log (thousands of
paid API calls across 10 providers) is out of scope for a portfolio project.
Instead we simulate a *plausible* logging pipeline: for every (prompt, model)
pair we draw quality/cost/latency/confidence from the provider's declared
base_quality/pricing/latency in models_catalog.json, plus task-complexity
penalties, tier-dependent reasoning-token verbosity, and calibrated noise.
This gives the meta-learner and bandit router genuinely heterogeneous,
learnable signal to train against -- the point of the project is the
*routing/learning system*, not the ground-truth benchmark data.

Outputs:
  data/task_prompts.csv     -- labeled prompt text for the task-type classifier
  data/interaction_logs.csv -- (task_type, features, model) -> quality/cost/latency/confidence
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.catalog import (  # noqa: E402
    DATA_DIR,
    MODELS,
    TIER_RESILIENCE,
    expected_output_tokens,
)

MODEL_IDS = [m["id"] for m in MODELS]

# ---------------------------------------------------------------------------
# 1. Diverse prompt templates per task type (used to synthesize free-text
#    prompts for the task-type text classifier -- original phrasings covering
#    short, long, technical, and everyday phrasing styles).
# ---------------------------------------------------------------------------
TASK_TEMPLATES = {
    "code_generation": [
        "Write a {lang} function that {action}.",
        "Implement a {lang} class to {action}.",
        "Fix the bug in this {lang} snippet that causes {action} to fail.",
        "Refactor this {lang} code so that {action} runs in less memory.",
        "Write unit tests in {lang} for a module that {action}.",
        "Build an async {lang} endpoint that {action} with proper error handling.",
        "Optimize this {lang} algorithm that {action} for better time complexity.",
        "Create a reusable {lang} utility that {action} and handles edge cases.",
        "Debug why my {lang} script throws an exception when it {action}.",
        "Design a clean {lang} API handler that {action}.",
    ],
    "summarization": [
        "Summarize the following article about {topic} in three sentences.",
        "Give a one-paragraph summary of this report on {topic}.",
        "Condense this {topic} meeting transcript into key action items.",
        "Write an executive summary of the attached {topic} whitepaper.",
        "Give me the TLDR and main takeaways from this {topic} thread.",
        "Distill this lengthy {topic} research paper into five bullet points.",
        "Recap the key decisions made during today's {topic} review.",
        "Provide a brief digest of recent updates in {topic}.",
        "Summarize the pros and cons covered in this {topic} memo.",
        "Turn these detailed notes on {topic} into a crisp two-minute brief.",
    ],
    "creative_writing": [
        "Write a short story about {topic} set in a near-future city.",
        "Compose a poem about {topic}.",
        "Draft a compelling product launch narrative for {topic}.",
        "Write dialogue between two characters discussing {topic}.",
        "Create an opening chapter for a sci-fi novel centered on {topic}.",
        "Write a witty blog post intro exploring {topic}.",
        "Draft a persuasive keynote speech about the future of {topic}.",
        "Imagine a fictional diary entry from someone witnessing {topic}.",
        "Craft an engaging brand manifesto inspired by {topic}.",
        "Write a lyrical essay reflecting on {topic}.",
    ],
    "math_reasoning": [
        "Solve this multi-step word problem involving {topic} and show your work.",
        "Prove that the given statement about {topic} holds for all n.",
        "Compute the derivative and explain each step for a function modeling {topic}.",
        "Work through this probability puzzle about {topic}.",
        "Solve this system of equations and verify the boundary conditions for {topic}.",
        "Derive the closed-form recurrence relation for this {topic} optimization problem.",
        "Calculate the expected value and variance of this {topic} distribution.",
        "Find the eigenvalues and check stability of this {topic} matrix.",
        "Prove the asymptotic bound for this {topic} graph algorithm.",
        "Evaluate this definite integral step by step for a {topic} model.",
    ],
    "qa_factual": [
        "What are the main causes of {topic}?",
        "Explain how {topic} works in simple terms.",
        "When and why did {topic} become significant?",
        "Compare and contrast two approaches to {topic}.",
        "What is the difference between standard methods in {topic}?",
        "Why do experts disagree about {topic}?",
        "Give an overview of the core principles behind {topic}.",
        "How does {topic} impact enterprise architecture today?",
        "What are the key historical milestones in {topic}?",
        "Answer this technical question about {topic} with clear examples.",
    ],
    "translation": [
        "Translate this paragraph about {topic} into French.",
        "Translate the following {topic} product description into Spanish, preserving tone.",
        "Convert this {topic} legal clause from German to English.",
        "Localize these {topic} UI strings into Japanese and Korean.",
        "Translate this {topic} technical documentation from Chinese into English.",
        "Rewrite this {topic} customer announcement in natural Italian.",
        "Provide a faithful Portuguese translation of this {topic} guide.",
        "Translate these error messages about {topic} into German.",
        "Translate this {topic} academic abstract from French to English.",
        "Adapt this {topic} marketing email into idiomatic Spanish.",
    ],
    "classification": [
        "Classify this customer ticket about {topic} into a support category.",
        "Label the following {topic} news headline by topic category.",
        "Tag this {topic} document with the correct compliance category.",
        "Categorize these incoming {topic} bug reports by severity and component.",
        "Assign the right taxonomy label to this {topic} product listing.",
        "Route this {topic} inquiry to billing, technical, or account teams.",
        "Predict which department owns this {topic} escalation.",
        "Sort these {topic} user queries into predefined intent buckets.",
        "Flag whether this {topic} submission violates policy or passes review.",
        "Map each {topic} expense line item to its accounting category.",
    ],
    "sentiment_analysis": [
        "Determine the sentiment of this review about {topic}.",
        "Analyze the emotional tone of this social media post about {topic}.",
        "Score this {topic} customer feedback as positive, neutral, or negative.",
        "Detect frustration or satisfaction signals in this {topic} survey response.",
        "Measure the polarity and urgency of this {topic} forum comment.",
        "Identify whether this {topic} product review is enthusiastic, mixed, or critical.",
        "Evaluate the net sentiment trend across these {topic} testimonials.",
        "Rate the emotional valence of this {topic} app store review.",
        "Extract tone and attitude toward {topic} from this user tweet.",
        "Classify the mood of this {topic} feedback message as happy, angry, or neutral.",
    ],
    "data_extraction": [
        "Extract all named entities and dates from this {topic} document.",
        "Pull the key-value fields out of this {topic} invoice text.",
        "Extract structured JSON fields from this {topic} contract excerpt.",
        "Parse names, emails, phone numbers, and amounts from this {topic} receipt.",
        "Convert this unstructured {topic} report into a normalized CSV table.",
        "Extract all line items, SKUs, and tax totals from this {topic} purchase order.",
        "Pull structured schema attributes from this messy {topic} HTML snippet.",
        "Identify all organizations, people, and locations in this {topic} filing.",
        "Extract dates, deadlines, and obligations from this {topic} SLA text.",
        "Parse the metrics and KPIs mentioned in this {topic} earnings transcript into JSON.",
    ],
    "conversational": [
        "Continue this customer support chat about {topic} helpfully.",
        "Respond as a friendly assistant to a user question about {topic}.",
        "Have a multi-turn conversation helping a user plan {topic}.",
        "Reply empathetically to a confused customer asking about {topic}.",
        "Act as a patient tutor guiding a student through {topic}.",
        "Brainstorm ideas interactively with me for a project on {topic}.",
        "Roleplay a helpful onboarding specialist explaining {topic}.",
        "Keep this casual back-and-forth dialogue going about {topic}.",
        "Ask clarifying follow-up questions to help a user troubleshoot {topic}.",
        "Give a warm, conversational reply to someone exploring {topic}.",
    ],
}

LANGS = [
    "Python", "JavaScript", "TypeScript", "Go", "Java", "C++", "Rust", "SQL", "Bash", "Kotlin",
]
ACTIONS = [
    "reverses a linked list", "parses a CSV file", "detects duplicate entries",
    "sorts a nested list", "validates an email address", "caches API responses",
    "computes a moving average", "merges two sorted arrays", "rate-limits requests",
    "serializes an object to JSON", "queries top customers by spend",
    "retries failed HTTP calls with backoff", "streams paginated results",
    "evaluates concurrent worker pools", "verifies JWT signatures",
]
TOPICS = [
    "climate change", "quarterly earnings", "supply chain logistics", "renewable energy",
    "machine learning", "urban planning", "healthcare policy", "cybersecurity",
    "space exploration", "e-commerce trends", "remote work", "financial markets",
    "genomics", "electric vehicles", "cloud infrastructure", "social media",
    "education technology", "agriculture", "cryptocurrency", "public transit",
    "autonomous robotics", "semiconductor manufacturing", "quantum computing", "SaaS retention",
]

TASK_TYPES = list(TASK_TEMPLATES.keys())


def synth_prompt(task_type: str) -> str:
    tmpl = random.choice(TASK_TEMPLATES[task_type])
    return tmpl.format(
        lang=random.choice(LANGS),
        action=random.choice(ACTIONS),
        topic=random.choice(TOPICS),
    )


def build_task_prompts(n_per_type: int = 300) -> pd.DataFrame:
    rows = []
    for task_type in TASK_TYPES:
        for _ in range(n_per_type):
            rows.append({"prompt": synth_prompt(task_type), "task_type": task_type})
    df = pd.DataFrame(rows).sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Interaction logs: simulate historical (task, model) -> outcome records.
# ---------------------------------------------------------------------------

def simulate_outcome(model: dict, task_type: str, complexity: float, prompt_tokens: int) -> dict:
    """Ground-truth data-generating process for one (model, task) interaction.
    Single source of truth shared by the offline dataset generator (this
    script) and scripts/evaluate_bandit.py's online simulation, so the bandit
    evaluation is tested against the exact same DGP the meta-learner was
    trained on."""
    base_q = model["base_quality"][task_type]
    tier = model["tier"]
    tier_resilience = TIER_RESILIENCE[tier]
    quality = base_q - tier_resilience * complexity
    quality += np.random.normal(0, 0.032)
    quality = float(np.clip(quality, 0.01, 0.99))

    base_out = expected_output_tokens(tier, task_type, complexity, prompt_tokens)
    output_tokens = int(np.clip(base_out + np.random.normal(0, max(12.0, base_out * 0.10)), 15, 4000))
    cost = (prompt_tokens / 1000) * model["cost_per_1k_input"] + (output_tokens / 1000) * model["cost_per_1k_output"]

    latency = model["base_latency_ms"] + model["latency_per_1k_tokens_ms"] * (output_tokens / 1000)
    latency *= (1 + 0.25 * complexity)
    latency += np.random.normal(0, latency * 0.06)
    latency = float(max(80, latency))

    confidence = quality + 0.04 * complexity + np.random.normal(0, 0.035)
    confidence = float(np.clip(confidence, 0.01, 0.99))

    return {
        "output_tokens": output_tokens,
        "quality": round(quality, 4),
        "cost_usd": round(cost, 6),
        "latency_ms": round(latency, 1),
        "confidence": round(confidence, 4),
    }


def expected_outcome(model: dict, task_type: str, complexity: float, prompt_tokens: int) -> dict:
    """Noise-free expected value of simulate_outcome -- used only to define
    the 'oracle' in the bandit regret evaluation (scripts/evaluate_bandit.py),
    never fed to the router itself (that would leak ground truth)."""
    base_q = model["base_quality"][task_type]
    tier = model["tier"]
    quality = float(np.clip(base_q - TIER_RESILIENCE[tier] * complexity, 0.01, 0.99))
    output_tokens = expected_output_tokens(tier, task_type, complexity, prompt_tokens)
    cost = (prompt_tokens / 1000) * model["cost_per_1k_input"] + (output_tokens / 1000) * model["cost_per_1k_output"]
    latency = (model["base_latency_ms"] + model["latency_per_1k_tokens_ms"] * (output_tokens / 1000)) * (1 + 0.25 * complexity)
    confidence = float(np.clip(quality + 0.04 * complexity, 0.01, 0.99))
    return {"quality": quality, "cost_usd": cost, "latency_ms": latency, "confidence": confidence}


def simulate_logs(n_tasks: int = 2500) -> pd.DataFrame:
    rows = []
    task_id = 0
    for _ in range(n_tasks):
        task_type = random.choice(TASK_TYPES)
        prompt = synth_prompt(task_type)
        prompt_tokens = int(np.clip(np.random.lognormal(mean=5.1, sigma=0.65), 20, 2500))
        complexity = float(np.clip(np.random.beta(2, 3), 0, 1))  # 0=easy, 1=hard
        task_id += 1
        for m in MODELS:
            outcome = simulate_outcome(m, task_type, complexity, prompt_tokens)
            rows.append({
                "task_id": task_id,
                "task_type": task_type,
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
                "complexity": round(complexity, 4),
                "model_id": m["id"],
                **outcome,
            })
    return pd.DataFrame(rows)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    prompts_df = build_task_prompts()
    prompts_path = DATA_DIR / "task_prompts.csv"
    prompts_df.to_csv(prompts_path, index=False)
    print(f"Wrote {len(prompts_df)} labeled prompts -> {prompts_path}")

    logs_df = simulate_logs()
    logs_path = DATA_DIR / "interaction_logs.csv"
    logs_df.to_csv(logs_path, index=False)
    print(f"Wrote {len(logs_df)} interaction log rows "
          f"({logs_df['task_id'].nunique()} tasks x {len(MODEL_IDS)} models) -> {logs_path}")


if __name__ == "__main__":
    main()
