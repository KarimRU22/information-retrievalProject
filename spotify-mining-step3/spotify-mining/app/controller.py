"""Bridges the blocking smolagents workflow (src/agents.py) to the Streamlit UI.

The workflow runs in a background thread so the Streamlit script can keep
re-rendering (live progress, approval prompts) while it's in flight. A single
module-level controller is enough for this project: one user, one run at a time.
"""
import queue
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import agents  # noqa: E402


class WorkflowController:
    def __init__(self):
        self.events: "queue.Queue[dict]" = queue.Queue()
        self.thread: threading.Thread | None = None
        self.running = False
        self.result = None
        self.pending_approval: str | None = None
        self._approval_event = threading.Event()
        self._approval_answer = False

    def _progress_cb(self, event: dict):
        self.events.put(event)

    def _approval_cb(self, question: str) -> bool:
        self.pending_approval = question
        self._approval_event.clear()
        self.events.put({"type": "approval_request", "question": question})
        self._approval_event.wait()
        self.pending_approval = None
        return self._approval_answer

    def answer_approval(self, approved: bool):
        self._approval_answer = approved
        self._approval_event.set()

    def start(self, request: str):
        if self.running:
            return
        agents.progress_callback = self._progress_cb
        agents.approval_callback = self._approval_cb
        self.running = True
        self.result = None

        def _run():
            try:
                self.result = agents.run_workflow(request)
            except Exception as exc:  # surface to the UI instead of dying silently
                self.result = {"final_answer": f"ERROR: {exc}", "llm_log": []}
            finally:
                self.running = False
                self.events.put({"type": "done"})

        self.thread = threading.Thread(target=_run, daemon=True)
        self.thread.start()

    def drain_events(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                break
        return out


controller = WorkflowController()
