"""Step 4: the agents (smolagents). One main agent and 6 task agents.

  main agent (tool: ask_user_approval, managed agents: the 6 below)
    Agent 1 Data Transformation  -> tool_sample_and_transform
    Agent 2 Data Filtering       -> tool_filter_and_split
    Agent 3 Feature Extraction   -> tool_build_transactions
    Agent 4 Outlier Detection    -> tool_detect_outliers, tool_remove_outliers
    Agent 5 Algorithm Execution  -> tool_run_algorithms
    Agent 6 Evaluation           -> tool_evaluate

How the project rules are done here:
  - The task agents are "managed agents", so for the main agent they look like
    tools. It calls one, waits for the report, then decides the next step.
  - Task agents only get their own tools, so they can't start other agents.
  - Only the main agent can ask the user (plan + before removing outliers).
  - Logs: results/llm_log.jsonl (every LLM call), results/messages_log.jsonl
    (start messages and reports), results/final_summary.md.
  - Follow-ups use the same main agent with its memory, and set_parameters
    tells it which steps have to run again.

Run from the terminal:  python src/agents.py "your request"
"""
import json
import sys
import time
from pathlib import Path

from smolagents import LiteLLMModel, ToolCallingAgent, tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import tools as data_tools

LLM_LOG_PATH = config.RESULTS_DIR / "llm_log.jsonl"
MESSAGES_LOG_PATH = config.RESULTS_DIR / "messages_log.jsonl"
SUMMARY_PATH = config.RESULTS_DIR / "final_summary.md"
OLLAMA_MODEL_ID = "ollama_chat/qwen2.5:7b"
OLLAMA_API_BASE = "http://localhost:11434"

# Replaceable by the GUI: approval_callback(question: str) -> bool
approval_callback = lambda question: input(f"{question} [y/N] ").strip().lower().startswith("y")
# Replaceable by the GUI: progress_callback(event: dict) -> None
progress_callback = lambda event: None

RUN = {"id": None}          # id of the current run, written into every log line
_SESSION = {"main": None}   # the main agent is kept for follow-up requests


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _append(path: Path, entry: dict):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _event(event: dict):
    """Log a main<->task-agent message (start / report / approval) and show it in the GUI."""
    entry = {"run_id": RUN["id"], "timestamp": _now(), **event}
    _append(MESSAGES_LOG_PATH, entry)
    progress_callback(entry)


def _text(content) -> str:
    """ChatMessage content can be a string or a list of {'type': 'text', 'text': ...}."""
    if isinstance(content, list):
        return "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return "" if content is None else str(content)


# ---------------------------------------------------------------- LLM logging
class LoggingLiteLLMModel(LiteLLMModel):
    """A LiteLLMModel that records every call: agent, message sent, answer, duration."""

    def __init__(self, *args, agent_name: str = "unknown", **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_name = agent_name

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        t0 = time.perf_counter()
        result = super().generate(messages, stop_sequences, response_format, tools_to_call_from, **kwargs)
        last = messages[-1] if messages else None
        role = last.get("role") if isinstance(last, dict) else getattr(last, "role", "")
        content = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
        answer = _text(result.content)
        for tc in result.tool_calls or []:
            answer += f"\n[tool call] {tc.function.name}({json.dumps(tc.function.arguments, default=str)})"
        entry = {
            "run_id": RUN["id"],
            "agent": self.agent_name,
            "timestamp": _now(),
            "duration_s": round(time.perf_counter() - t0, 3),
            # the history (system prompt with role/rules/tools, task, earlier
            # steps) is sent every time; the newest message is the new part
            "n_messages_sent": len(messages),
            "message_sent": f"[{getattr(role, 'value', role)}] {_text(content)}",
            "answer": answer.strip(),
        }
        _append(LLM_LOG_PATH, entry)
        progress_callback({"type": "llm_call", **entry})
        return result


def make_model(agent_name: str) -> LoggingLiteLLMModel:
    return LoggingLiteLLMModel(model_id=OLLAMA_MODEL_ID, api_base=OLLAMA_API_BASE, agent_name=agent_name)


# ---------------------------------------------------------------- task agents
class TaskAgent(ToolCallingAgent):
    """A task agent that logs the start message it gets from the main agent,
    its report back, and how long the task took."""

    def __call__(self, task: str, **kwargs):
        _event({"type": "task_start", "from": "main_agent", "to": self.name, "message": task})
        t0 = time.perf_counter()
        try:
            report = super().__call__(task, **kwargs)
        except Exception as exc:
            _event({"type": "task_report", "from": self.name, "to": "main_agent", "status": "failed",
                    "message": f"FAILED: {exc}", "duration_s": round(time.perf_counter() - t0, 2)})
            raise
        _event({"type": "task_report", "from": self.name, "to": "main_agent", "status": "done",
                "message": str(report), "duration_s": round(time.perf_counter() - t0, 2)})
        return report


TASK_AGENT_SPECS = [
    ("data_transformation_agent",
     "Agent 1 (Data Transformation): samples the playlists and converts them into one clean table.",
     [data_tools.tool_sample_and_transform],
     "You are the Data Transformation task agent. Call tool_sample_and_transform once. Then "
     "report the numbers of records and features before and after the transformation, the "
     "missing values and the playlist/track/artist counts."),
    ("data_filtering_agent",
     "Agent 2 (Data Filtering): removes invalid, duplicate and irrelevant records and sets aside "
     "a hold-out test set.",
     [data_tools.tool_filter_and_split],
     "You are the Data Filtering task agent. Call tool_filter_and_split once. Then report the "
     "records removed for each reason and the train/test sizes."),
    ("feature_extraction_agent",
     "Agent 3 (Feature Extraction): builds one transaction (item set) per playlist.",
     [data_tools.tool_build_transactions],
     "You are the Feature Extraction task agent. Call tool_build_transactions once. Then report "
     "the item type, the number of transactions and unique items, and the items per "
     "transaction, for train and test."),
    ("outlier_detection_agent",
     "Agent 4 (Outlier Detection): task 'DETECT' finds outlier playlists and extremely rare items "
     "without changing data; task 'REMOVE' removes them (only after the user approved).",
     [data_tools.tool_detect_outliers, data_tools.tool_remove_outliers],
     "You are the Outlier Detection task agent. If your task says DETECT, call "
     "tool_detect_outliers once and report the method, the bounds and the numbers of outlier "
     "playlists and rare items FOUND (nothing is removed yet). If your task says REMOVE, call "
     "tool_remove_outliers once and report what was removed and kept."),
    ("algorithm_execution_agent",
     "Agent 5 (Algorithm Execution): runs Apriori, FP-Growth and Eclat on the prepared transactions.",
     [data_tools.tool_run_algorithms],
     "You are the Algorithm Execution task agent. Call tool_run_algorithms once. Then report "
     "the parameters and, for each algorithm, the runtime, peak memory, frequent itemsets and "
     "rules, and whether all three found the same itemsets."),
    ("evaluation_agent",
     "Agent 6 (Evaluation): evaluates the rules of the three algorithms and checks the top rules "
     "on the hold-out test playlists.",
     [data_tools.tool_evaluate],
     "You are the Evaluation task agent. Call tool_evaluate once. Then report for each "
     "algorithm the number of rules, mean support/confidence/lift, the mean hold-out "
     "confidence and lift of the top rules and how many are significant (p < 0.05)."),
]
COMMON_TASK_RULES = (" Rules: call only your own tools, never more than needed. If the tool "
                     "returns an error, report the error text exactly. Only report numbers the "
                     "tool returned; never invent numbers.")


def build_task_agents() -> dict:
    return {name: TaskAgent(tools=agent_tools, model=make_model(name), name=name,
                            description=description, instructions=instructions + COMMON_TASK_RULES,
                            max_steps=4)
            for name, description, agent_tools, instructions in TASK_AGENT_SPECS}


# ---------------------------------------------------------------- main agent
@tool
def ask_user_approval(question: str, action: str) -> str:
    """Ask the human user a yes/no question and wait for the answer.

    Args:
        question: a short, clear yes/no question with the relevant numbers.
        action: what the approval is for: "start_workflow" (your plan),
            "remove_outliers" (before outlier removal) or "other".

    Returns:
        "approved" if the user agreed, "rejected" if they did not.
    """
    if action == "start_workflow" and data_tools.DONE:  # the plan was approved already
        nxt = [s for s in data_tools.STEPS if s not in data_tools.DONE]
        return f"The plan was already approved and is running. Continue with: {nxt[0] if nxt else 'final answer'}."
    if action == "remove_outliers":  # show the tool's exact numbers next to the LLM's words
        rep = json.loads((config.RESULTS_DIR / f"agent4_outliers_{data_tools.PARAMS['level']}_report.json").read_text())
        question += (f"\n[Outlier Detection tool: {rep['length_outlier_playlists']:,} of "
                     f"{rep['playlists_before']:,} playlists have a length outside {rep['length_bounds']}, "
                     f"{rep['rare_items']:,} items appear in fewer than {config.MIN_ITEM_COUNT} playlists]")
    _event({"type": "approval_request", "from": "main_agent", "to": "user", "message": question,
            "action": action})
    ok = bool(approval_callback(question))
    if action == "remove_outliers":
        data_tools.record_outlier_decision(ok)
    _event({"type": "approval_result", "from": "user", "to": "main_agent",
            "message": "approved" if ok else "rejected", "action": action})
    return "approved" if ok else "rejected"


@tool
def set_parameters(n_playlists: int = None, level: str = None, min_support: float = None,
                   min_confidence: float = None, min_lift: float = None) -> dict:
    """Change workflow parameters, ONLY when the user asks for it in a follow-up request.
    Leave out every parameter the user did not mention.

    Args:
        n_playlists: new sample size.
        level: new item level, "artist" or "track".
        min_support: new minimum support.
        min_confidence: new minimum confidence.
        min_lift: new minimum lift.

    Returns:
        The current parameters and the steps that now have to run again, in order.
    """
    result = data_tools.set_params(n_playlists=n_playlists, level=level, min_support=min_support,
                                   min_confidence=min_confidence, min_lift=min_lift)
    _event({"type": "parameters", "from": "main_agent", "to": "workflow", "message": json.dumps(result)})
    return result


MAIN_INSTRUCTIONS = """You are the Main Agent. You manage a data-science workflow that mines
association rules from Spotify playlists with three algorithms (Apriori, FP-Growth, Eclat).
You never do data work yourself: you start ONE task agent at a time, wait for its report,
check it, and decide the next step. The tools take the user's parameters automatically,
so a short task text such as "Run your step." is enough for a task agent.

Full workflow (first request):
 0. Call ask_user_approval(action="start_workflow") with your plan written as
    "My plan: (1) data transformation: sample N playlists, (2) data filtering and hold-out
    split, (3) feature extraction: one transaction of <level>s per playlist, (4) outlier
    detection: IQR on playlist length + rare items, (5) algorithm execution: Apriori,
    FP-Growth, Eclat with min_support=..., min_confidence=..., min_lift=..., (6) evaluation
    on the hold-out playlists. Shall I start?"  If rejected, stop.
 1. data_transformation_agent
 2. data_filtering_agent
 3. feature_extraction_agent
 4. outlier_detection_agent with the task "DETECT". Then call ask_user_approval(
    action="remove_outliers") with the numbers it found, e.g. "The Outlier Detection agent
    found A outlier playlists (length outside [L, H]) and B extremely rare items. Shall I
    remove them?". If approved, call outlier_detection_agent again with the task "REMOVE".
    If rejected, remove nothing and go on with step 5.
 5. algorithm_execution_agent
 6. evaluation_agent

Rules:
- Run the steps once, in this order. If a report contains an error, read it: it names the
  step that must run first; run that step, then continue.
- Check every report: the counts must be positive.
- Follow-up requests come after a finished workflow. If the user changes a parameter, first
  call set_parameters with only the changed values; it tells you which steps must run again.
  Then start only those task agents, in order (for step 4 ask the approval again).
  If the user asks to rerun some agents without a change, start just those agents.
- Final answer: a short summary of what was done, then a comparison of the three algorithms
  (runtime, memory, itemsets, rules, agreement, hold-out results), naming the fastest and the
  slowest algorithm. Use only numbers from the task agent reports; never invent numbers.
"""


def build_main_agent(task_agents: dict) -> ToolCallingAgent:
    return ToolCallingAgent(tools=[ask_user_approval], model=make_model("main_agent"),
                            managed_agents=list(task_agents.values()), name="main_agent",
                            instructions=MAIN_INSTRUCTIONS, max_steps=25)


def tool_numbers_table() -> str:
    """The comparison table of the final summary, built from the tool reports
    (so the numbers never come from the LLM)."""
    level = data_tools.PARAMS["level"]
    a5 = config.RESULTS_DIR / f"agent5_algorithms_{level}_report.json"
    a6 = config.RESULTS_DIR / f"agent6_evaluation_{level}_report.json"
    if "evaluation" not in data_tools.DONE or not a5.exists() or not a6.exists():
        return ""
    r5, r6 = json.loads(a5.read_text()), json.loads(a6.read_text())
    lines = [f"Numbers from the tools (level={level}, min_support={r5['min_support']}, "
             f"min_confidence={r5['min_confidence']}, min_lift={r5['min_lift']}, "
             f"{r5['transactions']:,} training playlists, {r6['test_playlists']:,} hold-out playlists, "
             f"outlier removal: {r5['outlier_removal_applied']}):", "",
             "| algorithm | runtime (s) | peak memory (MB) | itemsets | rules | hold-out confidence (top 10) | significant (p<0.05) |",
             "|---|---|---|---|---|---|---|"]
    for algo, s in r5["per_algorithm"].items():
        e = r6["per_algorithm"][algo]
        lines.append(f"| {algo} | {s['runtime_s']} | {s['peak_memory_mb']} | {s['frequent_itemsets']} | "
                     f"{s['rules_found']} | {e['mean_holdout_confidence']} | {e['significant_rules_p_lt_0.05']}/{e['top_rules_checked']} |")
    speed = sorted(r5["per_algorithm"], key=lambda k: r5["per_algorithm"][k]["runtime_s"])
    lines += ["", f"Fastest: {speed[0]}, slowest: {speed[-1]}. Same itemsets in all three: "
              f"{r5['same_itemsets_all_three']}."]
    return "\n".join(lines)


def run_workflow(user_request: str, params: dict | None = None, follow_up: bool = False) -> dict:
    """Run one user request.
    params: the user's parameters (GUI form / CLI) for a new workflow.
    follow_up=True keeps the main agent and its memory from the previous request,
    so it can rerun only part of the workflow."""
    RUN["id"] = _now()
    if not follow_up or _SESSION["main"] is None:
        _SESSION["main"] = build_main_agent(build_task_agents())
        data_tools.DONE.clear()
        follow_up = False
    # follow-ups may change parameters and rerun steps; a first run may not
    data_tools.ALLOW_REDO["value"] = follow_up
    if follow_up:
        _SESSION["main"].tools["set_parameters"] = set_parameters
    else:
        _SESSION["main"].tools.pop("set_parameters", None)
    if params:
        data_tools.PARAMS.update(params)

    _event({"type": "user_request", "from": "user", "to": "main_agent", "message": user_request,
            "follow_up": follow_up})
    t0 = time.perf_counter()
    answer = str(_SESSION["main"].run(user_request, reset=not follow_up))
    # A small LLM sometimes gives its final answer too early. If the workflow was
    # started but is not finished, remind the main agent (it still decides the steps).
    for _ in range(3):
        missing = [s for s in data_tools.STEPS if s not in data_tools.DONE]
        if not missing or not data_tools.DONE:
            break
        reminder = (f"The workflow is not finished. Steps still to run, in order: {missing}. "
                    f"Continue now with the task agent for '{missing[0]}' and finish the workflow.")
        _event({"type": "reminder", "from": "workflow", "to": "main_agent", "message": reminder})
        answer = str(_SESSION["main"].run(reminder, reset=False))
    missing = [s for s in data_tools.STEPS if s not in data_tools.DONE]
    if missing and data_tools.DONE:  # started but did not finish: say so honestly
        answer = f"NOTE: the workflow is not complete, these steps did not run: {missing}.\n\n" + answer
    table = tool_numbers_table()
    if table:
        answer += "\n\n" + table
    _event({"type": "final_answer", "from": "main_agent", "to": "user", "message": answer,
            "duration_s": round(time.perf_counter() - t0, 2)})
    with open(SUMMARY_PATH, "a", encoding="utf-8") as fh:
        fh.write(f"## Run {RUN['id']}\n\n**Request:** {user_request}\n\n{answer}\n\n")
    return {"final_answer": answer, "run_id": RUN["id"]}


if __name__ == "__main__":
    # CLI: python src/agents.py "request"  [then type follow-up requests, empty line to quit]
    request = sys.argv[1] if len(sys.argv) > 1 else (
        "Mine association rules from artist-level Spotify playlist data and compare Apriori, "
        "FP-Growth and Eclat. Sample 20000 playlists, min_support=0.05, min_confidence=0.3, "
        "min_lift=1.0. Remove outliers.")
    print("\n=== FINAL ANSWER ===\n" + run_workflow(request, dict(data_tools.PARAMS))["final_answer"])
    while True:
        follow = input("\nFollow-up request (empty = quit): ").strip()
        if not follow:
            break
        print("\n=== FINAL ANSWER ===\n" + run_workflow(follow, follow_up=True)["final_answer"])
