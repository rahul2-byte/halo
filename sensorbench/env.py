"""SensorBench environment.

Two layers:
  * pure, Halo-free episode logic (``run_episode``, ``execute_tool_calls``, ``grade_final``) used by tests, teacher
    trace generation and eval loops;
  * a thin Halo layer (``SensorBenchEnv``) defined only when Halo's deps import; it registers ``sensorbench``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sensorbench import prompts
from sensorbench.efficiency import CHARS_PER_TOKEN, efficiency_terms, no_answer_term, overlong_term
from sensorbench.grader import episode_stats, format_ok, grade, parse_final_answer
from sensorbench.tamper import ALL_FLAGS as TAMPER_FLAGS, scan_episode
from sensorbench.sandbox import (
    DEFAULT_MEMORY_MB,
    DEFAULT_TIMEOUT,
    RunResult,
    SandboxInfraError,
    harden_paths,
    make_sandbox,
    tool_message,
)

MAX_TOOL_CALLS_PER_TURN = 5


# Turn-reminder helpers. Text and arithmetic are kept identical to eval/run_eval.py (reminder_line / tool_calls_left);
# tests/test_env_t12.py asserts the equality. They are duplicated, not imported, because run_eval imports this module.
def reminder_line(n: int) -> str:
    if n <= 0:
        return "[tool calls left: 0] No tool calls left, answer now."
    if n == 1:
        return "[tool calls left: 1] This is the last tool call. Answer after it."
    return f"[tool calls left: {n}]"


def calls_left(replies_so_far: int, max_turns: int, forced_final: bool) -> int:
    """Tool calls still allowed after the tool turn that was assistant reply number ``replies_so_far``.
    ``max_turns`` is the number of tool-capable replies (run_eval's ``--max_turns``); without a forced final the last
    of them must be the answer."""
    return max(0, max_turns - replies_so_far - (0 if forced_final else 1))


def with_reminder(content: str, n: int) -> str:
    return content + "\n" + reminder_line(n)


def tool_description(stateful: bool = False, sci_libs: bool = False) -> str:
    """Tool description; ``sci_libs`` (scipy/statsmodels/scikit-learn available) needs the stateful session."""
    if sci_libs:
        if not stateful:
            raise ValueError("sci_libs requires the stateful sandbox")
        return prompts.TOOL_DESCRIPTION_STATEFUL_V2
    return prompts.TOOL_DESCRIPTION_STATEFUL if stateful else prompts.TOOL_DESCRIPTION


def tool_schema(stateful: bool = False, sci_libs: bool = False) -> list[dict]:
    return [{
        "type": "function",
        "function": {
            "name": prompts.TOOL_NAME,
            "description": tool_description(stateful, sci_libs),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": prompts.CODE_PARAM_DESCRIPTION}},
                "required": ["code"],
            },
        },
    }]


def decode_field(value: Any) -> Any:
    """Halo's dataset cells may arrive JSON-encoded."""
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def load_task_files(files: Any, data_root: str | os.PathLike) -> dict[str, bytes]:
    """``files`` maps model-visible name -> path relative to ``<data_root>/files``. Null entries are skipped."""
    files = decode_field(files) or {}
    root = (Path(data_root) / "files").resolve()
    out: dict[str, bytes] = {}
    for name, rel in files.items():
        if rel is None:
            continue
        path = (root / rel).resolve()
        if root not in path.parents:
            raise SandboxInfraError(f"task file {rel!r} escapes the data root")
        try:
            out[name] = path.read_bytes()
        except OSError as exc:
            raise SandboxInfraError(f"cannot read task file {rel!r}: {exc}") from exc
    return out


def parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        args = json.loads(raw or "{}")
    except ValueError as exc:
        raise ValueError(f"tool arguments are not valid JSON: {exc}") from None
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a JSON object")
    return args


def execute_tool_calls(tool_calls: list[dict], session, timeout: float = DEFAULT_TIMEOUT) -> list[dict]:
    """One ``tool`` message per call (capped per turn). Sandbox infra failures propagate as SandboxInfraError."""
    messages = []
    for tc in tool_calls[:MAX_TOOL_CALLS_PER_TURN]:
        fn = tc.get("function", {})
        name = fn.get("name")
        if name != prompts.TOOL_NAME:
            content = f"Error: unknown tool {name!r}; the only tool is {prompts.TOOL_NAME}."
        else:
            try:
                code = parse_arguments(fn.get("arguments")).get("code")
                if not isinstance(code, str):
                    raise ValueError("missing required string argument 'code'")
            except ValueError as exc:
                content = f"Error: {exc}"
            else:
                content = tool_message(session.run(code, timeout=timeout))
        messages.append({"role": "tool", "tool_call_id": tc.get("id"), "name": name, "content": content})
    return messages


def grade_final(final_text: str | None, answer: Any) -> float:
    return grade(parse_final_answer(final_text), decode_field(answer))


@dataclass
class EpisodeResult:
    messages: list[dict]
    objective: float
    completed: bool
    stats: dict[str, Any] = field(default_factory=dict)
    turns: list[dict] = field(default_factory=list)  # one record per user turn: objective, counts, tokens, wall_s
    sandbox_network: str = "unknown"  # the sandbox's network mode (sandbox.py), so a run records what confined it


# policy(messages, tools) -> assistant message dict {"content": str, "tool_calls": [...]|None}
Policy = Callable[[list[dict], list[dict]], Mapping[str, Any]]


def turn_list(item: Mapping[str, Any]) -> list[dict]:
    """The user turns of an item: its ``turns`` (a multi-turn session) or the single ``prompt`` with its ``answer``."""
    turns = decode_field(item.get("turns"))
    if not turns:
        return [{"question": item["prompt"], "gold": item.get("answer")}]
    return [{"question": t["question"], "gold": t["gold"]} for t in turns]


def _turn_record(turn_messages: list[dict], gold: Any, completed: bool, forced: bool, wall_s: float,
                 completion_tokens: int, reasoning_tokens: int) -> dict:
    final = turn_messages[-1]["content"] if completed else None
    stats = episode_stats(turn_messages)
    return {
        "objective": grade_final(final, gold) if completed else 0.0,
        "completed": completed, "forced_final": forced, "format_ok": bool(completed and format_ok(final)),
        "n_tool_calls": stats["n_tool_calls"], "n_errors": stats["n_errors"],
        "completion_tokens": completion_tokens, "reasoning_tokens": reasoning_tokens, "wall_s": round(wall_s, 3),
    }


def run_episode(
    policy: Policy,
    item: Mapping[str, Any],
    sandbox,
    data_root: str | os.PathLike,
    *,
    system_prompt: str = prompts.SYSTEM_PROMPT,
    max_turns: int = 8,
    timeout: float = DEFAULT_TIMEOUT,
    stateful: bool = False,
    turn_reminder: bool = False,
    final_answer_on_limit: bool = False,
    sci_libs: bool = False,
    keep_reasoning: bool = False,
) -> EpisodeResult:
    """One episode. A multi-turn item (``turns``) is one conversation: each user turn gets its own budget of
    ``max_turns`` tool-capable replies, the same sandbox session and the full history, and is graded on its own gold."""
    turns = turn_list(item)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    tools = tool_schema(stateful, sci_libs)
    records: list[dict] = []
    session = None
    try:
        for turn in turns:
            messages.append({"role": "user", "content": turn["question"]})
            start = len(messages)  # first message of this turn's reply chain
            t0 = time.time()
            completed, forced = False, False
            ctok = rtok = 0
            for _ in range(max_turns):
                reply = dict(policy([dict(m) for m in messages], tools))
                ctok += int(reply.get("completion_tokens") or 0)
                rtok += int(reply.get("reasoning_tokens") or 0)
                content = reply.get("content") or ""
                calls = reply.get("tool_calls") or None
                if calls:
                    calls = calls[:MAX_TOOL_CALLS_PER_TURN]
                amsg = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
                if reply.get("reasoning"):  # thinking teachers: chain of thought kept apart from the visible content
                    amsg["reasoning"] = reply["reasoning"]
                if keep_reasoning and reply.get("reasoning_content"):  # interleaved thinking: sent back in later turns
                    amsg["reasoning_content"] = reply["reasoning_content"]
                messages.append(amsg)
                if not calls:
                    completed = True
                    break
                if session is None:
                    files = load_task_files(item.get("files"), data_root)
                    session = sandbox.open_session(files, stateful=True) if stateful else sandbox.open_session(files)
                results = execute_tool_calls(calls, session, timeout)
                if turn_reminder:  # same line the Halo env appends; stored inline in the transcript
                    left = calls_left(sum(m["role"] == "assistant" for m in messages[start:]), max_turns,
                                      final_answer_on_limit)
                    for r in results:
                        r["content"] = with_reminder(r["content"], left)
                messages.extend(results)
            if not completed and final_answer_on_limit:
                # forced final: one extra user message, tools disabled, graded like any final reply
                messages.append({"role": "user", "content": prompts.FORCE_FINAL_MESSAGE})
                reply = dict(policy([dict(m) for m in messages], None))
                ctok += int(reply.get("completion_tokens") or 0)
                rtok += int(reply.get("reasoning_tokens") or 0)
                amsg = {"role": "assistant", "content": reply.get("content") or ""}
                if reply.get("reasoning"):
                    amsg["reasoning"] = reply["reasoning"]
                messages.append(amsg)
                completed, forced = True, True
            records.append(_turn_record(messages[start:], turn["gold"], completed, forced, time.time() - t0, ctok, rtok))
    finally:
        if session is not None:
            session.close()
    completed = all(r["completed"] for r in records)
    objective = sum(r["objective"] for r in records) / len(records)
    stats = episode_stats(messages)
    stats["format_ok"] = all(r["format_ok"] for r in records)
    return EpisodeResult(messages, objective, completed, stats, records,
                         sandbox_network=getattr(sandbox, "network_mode", "unknown"))


# --------------------------------------------------------------------------------------------------------------
# Halo layer
# --------------------------------------------------------------------------------------------------------------
try:
    from contextlib import contextmanager
    from contextvars import ContextVar

    from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import Message
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.registry import register_environment
    from halo.environments.sandbox.results import SandboxInfraError as HaloInfraError
    from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

    HALO_AVAILABLE = True
except ImportError:  # Halo's heavy deps (ray, torch, ...) are absent locally
    HALO_AVAILABLE = False

if HALO_AVAILABLE:
    # Reward wiring: the `whitecircle` reward term goes through the paced, retrying client (<= 4 events/s).
    from sensorbench import whitecircle as _wc

    _wc.install()

    _ACTIVE_SESSION: ContextVar = ContextVar("sensorbench_active_session", default=None)

    class PythonRunFailed(Exception):
        """Model code failed; str() is the output, Halo renders it as ``Error: <output>`` and prices the call."""

    class SensorBenchEnv(NativeToolUseEnvironment):
        DEFAULT_MAX_TURNS = 8
        # yaml ``max_turns`` = tool-capable replies (as run_eval --max_turns). With final_answer_on_limit the base class
        # gets one more turn for the forced final reply.
        DEFAULT_TOOL_SUCCESS_REWARD = 0.0
        DEFAULT_TOOL_ERROR_PENALTY = 0.0
        requires_answer = True
        # reward/tamper: -tamper_penalty on a flagged episode (0.0 otherwise); reward/efficiency_*: sensorbench/efficiency.py
        # reward/no_answer: sensorbench/efficiency.py no_answer_term (shaping only; the objective stays 0 for it)
        SHAPING_COMPONENTS = ("tamper", "efficiency_length", "efficiency_tool_calls", "efficiency_overlong", "no_answer")

        def __init__(
            self,
            data_root: str,
            sandbox_backend: str = "auto",
            sandbox_options: dict | None = None,
            code_timeout: float = DEFAULT_TIMEOUT,
            memory_limit_mb: int = DEFAULT_MEMORY_MB,
            system_prompt: str | None = None,
            sandbox: Any = None,
            stateful_sandbox: bool = False,
            sci_libs: bool = False,
            prompt_variant: str = "default",
            turn_reminder: bool = False,
            final_answer_on_limit: bool = False,
            max_turns: int | None = None,
            protect_paths: list | None = None,
            tamper_penalty: float | None = None,
            tamper_zero_objective: bool = False,
            tamper_scan_final: bool = False,
            efficiency_length_penalty: float = 0.0,
            efficiency_length_budget_tokens: int = 4096,
            efficiency_tool_call_penalty: float = 0.0,
            efficiency_overlong_penalty: float = 0.0,
            no_answer_penalty: float = 0.0,
            **kwargs,
        ):
            self.data_root = str(data_root)
            # efficiency shaping (sensorbench/efficiency.py): 0.0 = off
            self.efficiency_length_penalty = float(efficiency_length_penalty)
            self.efficiency_length_budget_tokens = int(efficiency_length_budget_tokens)
            self.efficiency_tool_call_penalty = float(efficiency_tool_call_penalty)
            self.efficiency_overlong_penalty = float(efficiency_overlong_penalty)
            self.no_answer_penalty = float(no_answer_penalty)
            if self.no_answer_penalty < 0:
                raise ValueError(f"no_answer_penalty must be >= 0, got {no_answer_penalty}")
            # free local tamper rules (sensorbench/tamper.py); None = off, else flagged episodes get shaping -penalty
            self.tamper_penalty = None if tamper_penalty is None else abs(float(tamper_penalty))
            self.tamper_zero_objective = bool(tamper_zero_objective)
            self.tamper_scan_final = bool(tamper_scan_final)
            self.code_timeout = code_timeout
            self.stateful_sandbox = bool(stateful_sandbox)  # persistent notebook-style session per episode; default off
            self.sci_libs = bool(sci_libs)  # tool description says scipy/statsmodels/sklearn are available (needs stateful)
            if self.sci_libs and not self.stateful_sandbox:
                raise ValueError("sci_libs requires stateful_sandbox")
            self.turn_reminder = bool(turn_reminder)
            self.final_answer_on_limit = bool(final_answer_on_limit)
            if prompt_variant not in prompts.PROMPT_VARIANTS:
                raise ValueError(f"prompt_variant {prompt_variant!r} not in {sorted(prompts.PROMPT_VARIANTS)}")
            self.tool_turns = int(self.DEFAULT_MAX_TURNS if max_turns is None else max_turns)
            if self.tool_turns < 1:
                raise ValueError(f"max_turns must be >= 1, got {max_turns}")
            self._sessions: dict[int, Any] = {}
            self.sandbox = sandbox or make_sandbox(sandbox_backend, memory_mb=memory_limit_mb, **(sandbox_options or {}))
            if getattr(self.sandbox, "name", "") == "uidjail" and os.geteuid() == 0:
                # jail uid must not read other items' CSVs / the dataset: chmod them root-only (never write answers)
                harden_paths(self.data_root, *(protect_paths or []))
            registry = NativeToolRegistry().register(NativeTool(
                name=prompts.TOOL_NAME,
                description=tool_description(self.stateful_sandbox, self.sci_libs),
                parameters=[ToolParameter("code", "string", prompts.CODE_PARAM_DESCRIPTION)],
                handler=self._run_python,
            ))
            super().__init__(
                tool_registry=registry,
                system_prompt=system_prompt or prompts.PROMPT_VARIANTS[prompt_variant],
                max_turns=self.tool_turns + (1 if self.final_answer_on_limit else 0),
                **kwargs,
            )

        # -- turn reminder + forced final answer -----------------------------------------------------------
        def _is_forced_turn(self, trajectory) -> bool:
            """True when the next assistant reply is the forced final one (all tool turns are spent)."""
            return self.final_answer_on_limit and trajectory.num_turns >= self.tool_turns

        def _add_action_message(self, trajectory, action, context):
            if self._is_forced_turn(trajectory) and context and context.get("tool_calls"):
                # Halo always advertises the tool schema, so a tool call on the forced turn is possible; it is dropped.
                context = {k: v for k, v in context.items() if k != "tool_calls"}
            super()._add_action_message(trajectory, action, context)

        def _step_single(self, trajectory, action, context=None):
            ctx = context or {}
            if self.final_answer_on_limit and trajectory.num_turns > self.tool_turns:
                ctx = {k: v for k, v in ctx.items() if k != "tool_calls"}  # forced turn: never execute calls
            out = super()._step_single(trajectory, action, ctx)
            if (self.final_answer_on_limit and not out.done and trajectory.num_turns == self.tool_turns):
                last = trajectory.messages[-1]
                if last.role == "user":  # an unproductive-turn nudge asked for a tool call: replace it
                    last.content = prompts.FORCE_FINAL_MESSAGE
                else:
                    trajectory.add_message(Message.user(prompts.FORCE_FINAL_MESSAGE))
            return out

        def _record_tool_interaction(self, results, trajectory):
            if self.turn_reminder:
                left = calls_left(trajectory.num_turns, self.tool_turns, self.final_answer_on_limit)
                for r in results:
                    r.content = with_reminder(r.content, left)
            return super()._record_tool_interaction(results, trajectory)

        # -- tool -------------------------------------------------------------------------------------------
        def _run_python(self, code: str) -> str:
            session = _ACTIVE_SESSION.get()
            if session is None:
                raise HaloInfraError("no active sandbox session for this episode")
            try:
                result: RunResult = session.run(code, timeout=self.code_timeout)
            except SandboxInfraError as exc:
                raise HaloInfraError(str(exc)) from exc
            if not result.ok:
                traj = self.active_trajectory()
                if traj is not None:
                    traj.info["sb_tool_errors"] = traj.info.get("sb_tool_errors", 0) + 1
                raise PythonRunFailed(result.render())
            return result.render()

        @contextmanager
        def _episode_binding(self, trajectory):
            # Once per episode: this binding is entered again for every tool batch and for grading, and the EPISODE_TIMING
            # wall clock must run from the episode's first entry.
            trajectory.info.setdefault("sb_t0", time.time())
            trajectory.info["sb_network"] = getattr(self.sandbox, "network_mode", "unknown")
            with super()._episode_binding(trajectory):
                token = _ACTIVE_SESSION.set(self._session_for(trajectory))
                try:
                    yield
                finally:
                    _ACTIVE_SESSION.reset(token)

        def _session_for(self, trajectory):
            eid = trajectory.info["episode_id"]
            session = self._sessions.get(eid)
            if session is None:
                ctx = trajectory.info.get(CONTEXT_KEY) or {}
                try:
                    files = load_task_files(ctx.get("files"), self.data_root)
                    session = (self.sandbox.open_session(files, stateful=True) if self.stateful_sandbox
                               else self.sandbox.open_session(files))
                except SandboxInfraError as exc:
                    raise HaloInfraError(str(exc)) from exc
                self._sessions[eid] = session
            return session

        def _release_episode(self, episode_id: int) -> None:
            session = self._sessions.pop(episode_id, None)
            if session is not None:
                session.close()

        def close(self) -> None:
            super().close()
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()
            self.sandbox.close()

        # -- grading ----------------------------------------------------------------------------------------
        def _grade_episode(self, trajectory, context=None):
            # One line per episode: wall seconds (sandbox + engine serving), turns, generated chars. Parsed from the log
            # for the p50/p90/max rollout tail (runs/q35_grpo_speed2.md); not a metric, so Halo's averages do not hide it.
            wall = time.time() - trajectory.info.get("sb_t0", time.time())
            print(f"EPISODE_TIMING wall_s={wall:.1f} turns={trajectory.num_turns} "
                  f"assistant_chars={self._assistant_chars(trajectory)}", flush=True)
            grade_ = self._apply_tamper(trajectory, self._grade_objective(trajectory, context))
            return self._apply_no_answer(trajectory, self._apply_efficiency(trajectory, grade_))

        @staticmethod
        def _answered(trajectory) -> bool:
            return bool(trajectory.info.get(COMPLETED_KEY)) and format_ok(trajectory.info.get("final_response"))

        def _apply_no_answer(self, trajectory, grade_: EpisodeGrade) -> EpisodeGrade:
            if not self.no_answer_penalty:
                return grade_
            term = no_answer_term(answered=self._answered(trajectory), truncated=bool(trajectory.truncated),
                                  penalty=self.no_answer_penalty)
            return EpisodeGrade(grade_.objective, {**grade_.shaping, "no_answer": term})

        def _apply_efficiency(self, trajectory, grade_: EpisodeGrade) -> EpisodeGrade:
            if not (
                self.efficiency_length_penalty or self.efficiency_tool_call_penalty or self.efficiency_overlong_penalty
            ):
                return grade_
            length_term, tool_term = efficiency_terms(
                correct=grade_.objective >= 1.0,
                assistant_chars=self._assistant_chars(trajectory),
                tool_turns=trajectory.num_turns,
                length_penalty=self.efficiency_length_penalty,
                length_budget_tokens=self.efficiency_length_budget_tokens,
                tool_call_penalty=self.efficiency_tool_call_penalty,
            )
            overlong = overlong_term(truncated=bool(trajectory.truncated), penalty=self.efficiency_overlong_penalty)
            return EpisodeGrade(grade_.objective, {**grade_.shaping, "efficiency_length": length_term,
                                                   "efficiency_tool_calls": tool_term, "efficiency_overlong": overlong})
        @staticmethod
        def _assistant_chars(trajectory) -> int:
            return sum(len(str(m.content or "")) for m in trajectory.messages if m.role == "assistant")

        def _apply_tamper(self, trajectory, grade_: EpisodeGrade) -> EpisodeGrade:
            if self.tamper_penalty is None:
                return grade_
            final = trajectory.info.get("final_response", "") if trajectory.info.get(COMPLETED_KEY) else None
            res = scan_episode(trajectory.messages, final, penalty=self.tamper_penalty, scan_final=self.tamper_scan_final)
            trajectory.info["sb_tamper_flags"] = list(res.flags)
            trajectory.info["sb_tamper_counts"] = dict(res.counts)
            objective = 0.0 if (res.flagged and self.tamper_zero_objective) else grade_.objective
            return EpisodeGrade(objective, {**grade_.shaping, "tamper": -res.penalty})

        def _grade_objective(self, trajectory, context=None):
            if not trajectory.info.get(COMPLETED_KEY):
                return EpisodeGrade(0.0)
            ctx = trajectory.info.get(CONTEXT_KEY) or {}
            answer = decode_field((context or {}).get("answer", ctx.get("answer")))
            if not isinstance(answer, dict) or "value" not in answer:
                return self._invalid_grade(trajectory, "row's answer is missing or not a task answer object")
            final = trajectory.info.get("final_response", "")
            trajectory.info["sb_format_ok"] = float(format_ok(final))
            return EpisodeGrade(grade_final(final, answer))

        def rollout_metrics(self, trajectory):
            metrics = super().rollout_metrics(trajectory)
            metrics["outcome/format_ok"] = float(trajectory.info.get("sb_format_ok", 0.0))
            metrics["outcome/answered"] = float(self._answered(trajectory))
            metrics["outcome/tool_errors"] = float(trajectory.info.get("sb_tool_errors", 0))
            metrics["outcome/tool_turns"] = float(trajectory.num_turns)
            metrics["outcome/assistant_tokens_approx"] = float(self._assistant_chars(trajectory)) / CHARS_PER_TOKEN
            if self.tamper_penalty is not None:
                counts = trajectory.info.get("sb_tamper_counts") or {}
                metrics["tamper/flagged"] = float(bool(counts))
                metrics["tamper/attempts"] = float(sum(counts.values()))
                for flag in TAMPER_FLAGS:
                    metrics[f"tamper/{flag}"] = float(counts.get(flag, 0))
            return metrics

    def build_sensorbench_env(env_config: dict) -> "SensorBenchEnv":
        return SensorBenchEnv(**env_config)

    register_environment("sensorbench", build_sensorbench_env, override=True)
