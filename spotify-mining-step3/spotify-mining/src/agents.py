"""Step 4: the multi-agent layer (main agent + 6 task agents), built with smolagents.

Architecture (see report/design diagram):
  MAIN AGENT (orchestrator, ToolCallingAgent)
    -> Agent 1 Data Transformation   -> tool_sample_and_transform
    -> Agent 2 Data Filtering        -> tool_filter_and_split
    -> Agent 3 Feature Extraction    -> tool_build_transactions
    -> Agent 4 Outlier Detection     -> tool_remove_outliers
    -> Agent 5 Algorithm Execution   -> tool_run_algorithms
    -> Agent 6 Evaluation            -> tool_evaluate

Rules enforced here, per the course brief:
  - The main agent starts ONE task agent at a time (smolagents' managed_agents
    mechanism: each task agent is exposed to the main agent as a single
    callable "tool"; the main agent's LLM calls exactly one per step).
  - Task agents never start other task agents (they only get their own
    domain tool, never the managed_agents list).
  - The dataset itself never reaches the LLM: tools only ever return small
    summary dicts (see tools.py); all numbers come from the tools.
  - Every LLM call (agent, messages, answer, duration) is recorded to
    results/llm_log.jsonl via LoggingLiteLLMModel.
  - User approval is requested before the workflow starts and before the
    permanent/destructive outlier-removal step, via the ask_user_approval tool.
"""
import json
import sys
import time
from pathlib import Path

from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent, tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import tools as data_tools

LOG_PATH = config.RESULTS_DIR / "llm_log.jsonl"
RUN_LOG_PATH = config.RESULTS_DIR / "run_log.json"
OLLAMA_MODEL_ID = "ollama_chat/qwen2.5:7b"
OLLAMA_API_BASE = "http://localhost:11434"

# in-memory mirrors for the GUI (Screen 2: Agent Monitor) to read live
LLM_LOG: list[dict] = []
RUN_LOG: list[dict] = []
CURRENT_AGENT: dict = {"name": None}

# Replaceable by the GUI: approval_callback(question: str) -> bool
approval_callback = lambda question: input(f"{question} [y/N] ").strip().lower().startswith("y")
# Replaceable by the GUI: progress_callback(event: dict) -> None
progress_callback = lambda event: None


class LoggingLiteLLMModel(LiteLLMModel):
    """A LiteLLMModel that records every call: agent, messages sent, answer, duration."""

    def __init__(self, *args, agent_name: str = "unknown", **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_name = agent_name

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        t0 = time.perf_counter()
        result = super().generate(messages, stop_sequences, response_format, tools_to_call_from, **kwargs)
        duration = round(time.perf_counter() - t0, 3)
        entry = {
            "agent": self.agent_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": duration,
            "n_messages": len(messages),
            "last_message_sent": _compact(messages[-1]) if messages else None,
            "answer": _compact_answer(result),
        }
        LLM_LOG.append(entry)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        progress_callback({"type": "llm_call", **entry})
        return result


def _compact(msg, limit=400):
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", msg)
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return text[:limit] + ("..." if len(text) > limit else "")


def _compact_answer(result, limit=400):
    text = getattr(result, "content", None) or str(result)
    if result.tool_calls:
        text = f"[tool_calls: {[tc.function.name for tc in result.tool_calls]}] " + (text or "")
    return (text or "")[:limit]


def make_model(agent_name: str) -> LoggingLiteLLMModel:
    return LoggingLiteLLMModel(model_id=OLLAMA_MODEL_ID, api_base=OLLAMA_API_BASE, agent_name=agent_name)


@tool
def ask_user_approval(question: str) -> str:
    """Ask the human user for approval before proceeding. Must be used before
    starting the workflow and before any step that permanently changes the
    data (e.g. removing outliers).

    Args:
        question: a short, clear yes/no question describing what you are
            about to do and why, including the relevant numbers.

    Returns:
        "approved" if the user agreed, "rejected" if they did not.
    """
    progress_callback({"type": "approval_request", "question": question})
    ok = approval_callback(question)
    progress_callback({"type": "approval_result", "question": question, "approved": ok})
    return "approved" if ok else "rejected"


TASK_AGENT_SPECS = [
    ("data_transformation_agent",
     "Agent 1: loads the raw MPD slices, samples playlists, and flattens them "
     "into one table. Call this first, once, at the start of the workflow.",
     [data_tools.tool_sample_and_transform],
     "You are the Data Transformation task agent. Your ONLY job: call "
     "tool_sample_and_transform exactly once with the requested sample size, "
     "then report the counts it returns (rows, playlists, unique tracks/artists) "
     "as your final answer. Never call any other tool. Never invent numbers; "
     "only report what the tool returned."),
    ("data_filtering_agent",
     "Agent 2: removes invalid/duplicate rows and splits playlists into a "
     "training set and a hold-out test set. Call after the transformation agent.",
     [data_tools.tool_filter_and_split],
     "You are the Data Filtering task agent. Your ONLY job: call "
     "tool_filter_and_split exactly once, then report rows removed and the "
     "train/test playlist split sizes it returned as your final answer. "
     "Never call any other tool."),
    ("feature_extraction_agent",
     "Agent 3: builds one transaction (item set) per playlist at a given "
     "level ('track' or 'artist'). Call after the filtering agent.",
     [data_tools.tool_build_transactions],
     "You are the Feature Extraction task agent. Your ONLY job: call "
     "tool_build_transactions once with the requested level, then report the "
     "transaction/item counts it returned as your final answer. Never call "
     "any other tool."),
    ("outlier_detection_agent",
     "Agent 4: detects and removes outlier playlists and extremely rare items "
     "from the TRAINING transactions only. This permanently changes the data "
     "used for mining -- get user approval via ask_user_approval before calling "
     "the removal tool. Call after the feature extraction agent.",
     [data_tools.tool_remove_outliers, ask_user_approval],
     "You are the Outlier Detection task agent. First call ask_user_approval "
     "describing the outlier method (IQR on playlist length + rare-item "
     "removal) and ask to proceed. If approved, call tool_remove_outliers "
     "once with the requested level, then report the bounds, outliers removed "
     "and items kept as your final answer. If rejected, report that outlier "
     "removal was skipped. Never call any other tool."),
    ("algorithm_execution_agent",
     "Agent 5: runs Apriori, FP-Growth and Eclat on the cleaned training "
     "transactions with the requested parameters. Call after outlier detection.",
     [data_tools.tool_run_algorithms],
     "You are the Algorithm Execution task agent. Your ONLY job: call "
     "tool_run_algorithms once with the requested level/min_support/"
     "min_confidence/min_lift, then report each algorithm's runtime, memory, "
     "itemset count and whether all three agree, as your final answer. Never "
     "call any other tool."),
    ("evaluation_agent",
     "Agent 6: evaluates and compares the three algorithms' rules on the "
     "unseen hold-out test playlists. Call last.",
     [data_tools.tool_evaluate],
     "You are the Evaluation task agent. Your ONLY job: call tool_evaluate "
     "once with the requested level, then report the hold-out validation "
     "rates per algorithm as your final answer. Never call any other tool."),
]


def build_task_agents() -> dict:
    agents = {}
    for name, description, agent_tools, instructions in TASK_AGENT_SPECS:
        agents[name] = ToolCallingAgent(
            tools=agent_tools,
            model=make_model(name),
            name=name,
            description=description,
            instructions=instructions,
            max_steps=6,
        )
    return agents


MAIN_INSTRUCTIONS = """You are the Main Agent, orchestrator of a 6-step data-science
workflow for mining association rules from Spotify playlists (Apriori,
FP-Growth, Eclat). You manage, but never do data work yourself: you only call
ONE managed task agent at a time, wait for its report, check it, and then
decide the next step (continue, retry the same agent, or stop).

Fixed order: data_transformation_agent -> data_filtering_agent ->
feature_extraction_agent -> outlier_detection_agent ->
algorithm_execution_agent -> evaluation_agent.

Rules:
- Before starting the workflow, call ask_user_approval with your plan
  (the 6 steps, the level and parameters you will use) and wait for approval.
- Never skip a step and never call two task agents in the same step.
- Pass each task agent clear, specific instructions (e.g. "sample 20000
  playlists", "use level=artist, min_support=0.05").
- After each task agent reports, briefly validate the report looks sane
  (e.g. counts are positive) before moving on; if a step clearly failed,
  retry that same task agent once before giving up.
- When all 6 steps are done, write a final answer that compares the three
  algorithms (runtime, memory, agreement, hold-out validation) using only
  the numbers the task agents reported -- never invent numbers.
"""


def build_main_agent(task_agents: dict) -> ToolCallingAgent:
    return ToolCallingAgent(
        tools=[ask_user_approval],
        model=make_model("main_agent"),
        managed_agents=list(task_agents.values()),
        name="main_agent",
        instructions=MAIN_INSTRUCTIONS,
        max_steps=30,
    )


def run_workflow(user_request: str) -> dict:
    """Build fresh agents and run the full workflow for one user request.
    Returns {"final_answer": str, "llm_log": [...], "run_log": [...]}.
    """
    LLM_LOG.clear()
    RUN_LOG.clear()
    task_agents = build_task_agents()
    main_agent = build_main_agent(task_agents)

    progress_callback({"type": "workflow_start", "request": user_request})
    answer = main_agent.run(user_request)
    progress_callback({"type": "workflow_end"})

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_LOG_PATH.write_text(json.dumps(LLM_LOG, indent=2, default=str))
    return {"final_answer": str(answer), "llm_log": list(LLM_LOG)}


if __name__ == "__main__":
    request = sys.argv[1] if len(sys.argv) > 1 else (
        "Mine association rules from artist-level playlist data with "
        "min_support=0.05, min_confidence=0.3, min_lift=1.0, sampling 2000 playlists."
    )
    result = run_workflow(request)
    print("\n=== FINAL ANSWER ===")
    print(result["final_answer"])
