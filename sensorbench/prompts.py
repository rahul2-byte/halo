"""System prompt, tool description and answer-format spec."""

TOOL_NAME = "run_python"

TOOL_DESCRIPTION = (
    "Run Python code (pandas and numpy are available) in a fresh process whose working directory holds the task's "
    "CSV files. Files you write there persist between calls. Use print() to see results. Output is truncated to "
    "4000 characters, a call is killed after 10 seconds, and there is no network access."
)

# Stateful-sandbox variant (env option / run_eval --stateful_sandbox); TOOL_DESCRIPTION above stays unchanged.
TOOL_DESCRIPTION_STATEFUL = (
    "Run Python code (pandas and numpy are available) in a persistent session whose working directory holds the "
    "task's CSV files. Variables and imports persist between calls within this task, like a notebook. Files you "
    "write there persist between calls. Use print() to see results. Output is truncated to "
    "4000 characters, a call is killed after 10 seconds (the session then restarts and its variables are lost), "
    "and there is no network access."
)

# Stateful + scientific libraries (env option sci_libs / run_eval --sci_libs); the two descriptions above stay unchanged.
TOOL_DESCRIPTION_STATEFUL_V2 = (
    "Run Python code (pandas, numpy, scipy, statsmodels and scikit-learn are available) in a persistent session whose "
    "working directory holds the task's CSV files. Variables and imports persist between calls within this task, like "
    "a notebook. Files you write there persist between calls. Use print() to see results. Output is truncated to "
    "4000 characters, a call is killed after 10 seconds (the session then restarts and its variables are lost), "
    "and there is no network access."
)

CODE_PARAM_DESCRIPTION = "Python source code to execute; read the CSV files by relative filename."

SYSTEM_PROMPT = """You are a careful time-series data analyst. You answer questions about sensor, fleet and meter data stored in CSV files in your working directory.

Use the run_python tool to inspect the files and compute the answer with pandas. Look at the data first (columns, dtypes, time zones, duplicates, missing values, sentinel values such as -999) before computing. Never guess or estimate a number you can compute, and do not quote numbers that did not come from tool output.

When you are done, stop calling tools and end your reply with exactly one line of this form, with nothing after it:
FINAL_ANSWER: {"value": <answer>, "unit": <unit or null>}

Answer format rules:
- Integers: a JSON number without decimals.
- Floats: a JSON number rounded to 3 decimals.
- Text answers: a JSON string.
- Timestamps: a JSON string in ISO-8601 UTC, e.g. "2025-03-30T01:15:00Z".
- Lists: a JSON list of strings.
- Use "unit": null when the question names no unit.
Write the FINAL_ANSWER line only once."""


# Optional extra guidance for no-training eval experiments (run_eval --prompt_variant efficient). Never used by training.
EFFICIENCY_PARAGRAPH = (
    "Work efficiently, because tool calls are limited. Plan before you write code. In your FIRST call, inspect all "
    "relevant columns, dtypes, time zones and sentinel values together. Do several steps per call instead of one step "
    "per call. When a value is computed, verify it once and then give the answer. Do not repeat inspections you "
    "have already done."
)

SYSTEM_PROMPT_EFFICIENT = SYSTEM_PROMPT + "\n\n" + EFFICIENCY_PARAGRAPH

PROMPT_VARIANTS = {"default": SYSTEM_PROMPT, "efficient": SYSTEM_PROMPT_EFFICIENT}

# `efficient` + a note on the extra libraries (run_eval --prompt_variant efficient_libs). Pair with --sci_libs.
LIBS_PARAGRAPH = (
    "Besides pandas and numpy you may use scipy, statsmodels and scikit-learn when they make a computation more "
    "reliable than hand-written code (statistical tests, regression, interpolation, robust statistics)."
)
SYSTEM_PROMPT_EFFICIENT_LIBS = SYSTEM_PROMPT_EFFICIENT + " " + LIBS_PARAGRAPH
PROMPT_VARIANTS["efficient_libs"] = SYSTEM_PROMPT_EFFICIENT_LIBS

FORCE_FINAL_MESSAGE = "Tool budget used up. Reply now with your FINAL_ANSWER line only."
