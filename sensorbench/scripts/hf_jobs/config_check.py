"""CPU-safe G1 precheck (no GPU, no Ray cluster, no White Circle call, no model).

Parses the YAML through Halo's env-arm dataclasses, then catches what would crash the trainer at startup:
env import/registration, reward-term parsing, env construction, one scripted episode graded end to end, dataset columns.
Needs DATA_REPO (+ HF_TOKEN) in the job env for steps 3-4. Exits non-zero on any failure; prints G1 PRECHECK OK at the end.
"""
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments

sys.argv = ["environmental.py", *sys.argv[1:]]
parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments))
values = parser.load_values()
# CPU-only check: report the real GPU-ish settings, then neutralize them for this parse only (yaml untouched).
_GPU_KEYS = ("bf16", "fp16", "tf32", "bf16_full_eval", "fp16_full_eval", "torch_compile", "use_liger_kernel", "use_vllm")
print("  real config values (before CPU overrides):", {k: values.get(k, "<unset>") for k in _GPU_KEYS + ("attn_implementation",)})
for _k in ("bf16", "fp16", "tf32", "bf16_full_eval", "fp16_full_eval", "torch_compile"):
    if _k in values:
        values[_k] = False
values["use_cpu"] = True
out = parser.parse_dict(values)
args, env, async_cfg, grpo = out[0], out[1], out[2], out[3]
print("CONFIG OK")
for k in ("seed", "push_to_hub", "hub_model_id", "hub_private_repo", "save_strategy", "save_steps", "max_steps", "num_generations",
          "per_device_train_batch_size", "gradient_accumulation_steps", "report_to"):
    print(f"  {k} = {getattr(grpo, k, getattr(args, k, '<n/a>'))!r}")
print("  environment_type =", env.environment_type, "| environment_kwargs =", env.environment_kwargs)


# ---------------------------------------------------------------------------------------------------------------
# G1 precheck beyond config parsing
# ---------------------------------------------------------------------------------------------------------------
import asyncio
import json
import os
import tarfile
import traceback
from pathlib import Path

FAILS: list[str] = []


def step(name):
    def deco(fn):
        print(f"\n== {name}")
        try:
            fn()
        except SystemExit:
            raise
        except BaseException as exc:  # noqa: BLE001 - every failure is reported, then exit non-zero
            traceback.print_exc()
            FAILS.append(f"{name}: {type(exc).__name__}: {exc}")
        return fn
    return deco


ENV_CONFIG = env.to_env_config()
DATA_ROOT = Path(ENV_CONFIG["data_root"])
STATE: dict = {}


@step("1. import sensorbench.env (whitecircle.install + register_environment)")
def _():
    import sensorbench.env as sbenv
    from halo.environments.registry import build_environment  # noqa: F401
    from halo.rewards import composer
    from halo.rewards.terms import WhiteCircleTerm
    from sensorbench import whitecircle as wc

    assert sbenv.HALO_AVAILABLE, "HALO_AVAILABLE is False: Halo env deps did not import"
    scorer_cls = composer.SCORERS[WhiteCircleTerm]
    assert scorer_cls.__name__ == "PacedWhiteCircleScorer", f"scorer patch NOT installed: {scorer_cls.__name__}"
    print("  registered environment name: sensorbench | environment_type in yaml:", env.environment_type)
    assert env.environment_type == "sensorbench"
    print("  White Circle scorer patch installed:", scorer_cls.__name__, "| pacer rate events/s =", wc.events_per_second())


@step("2. reward terms via Halo parse_reward_terms")
def _():
    from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms

    terms = parse_reward_terms(env.rewards, ENVIRONMENT_REWARD_SOURCES)
    STATE["terms"] = terms
    for t in terms:
        view = getattr(t, "view", None)
        print(f"  source={t.source} name={t.name} weight={t.weight} view={getattr(view, 'value', view)}")
    assert any(t.source == "environment" for t in terms), "no environment (objective) term"


@step("3a. fetch dataset (DATA_REPO parquet + files.tar)")
def _():
    from huggingface_hub import snapshot_download

    repo = os.environ.get("DATA_REPO")
    assert repo, "DATA_REPO not set in the job env"
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(DATA_ROOT))
    tar = DATA_ROOT / "files.tar"
    if tar.exists() and not (DATA_ROOT / "files").is_dir():
        with tarfile.open(tar) as tf:
            tf.extractall(DATA_ROOT)
    assert (DATA_ROOT / "files").is_dir(), f"{DATA_ROOT}/files missing after extraction"
    print("  data_root:", DATA_ROOT, "| files dirs:", len(list((DATA_ROOT / "files").iterdir())))


@step("4. dataset columns (prompt, answer, files as JSON strings)")
def _():
    import pyarrow.parquet as pq

    path = DATA_ROOT / "train.parquet"
    assert path.exists(), f"{path} missing"
    table = pq.read_table(path)
    cols = table.column_names
    print("  rows:", table.num_rows, "| columns:", cols)
    need = [args.prompt_field, args.answer_field, *[c for c in ("files",)]]
    missing = [c for c in need if c not in cols]
    assert not missing, f"missing columns {missing}"
    row = table.slice(0, 1).to_pylist()[0]
    for c in (args.answer_field, "files"):
        assert isinstance(row[c], str), f"column {c!r} is {type(row[c]).__name__}, expected a JSON string"
        json.loads(row[c])
    assert isinstance(row[args.prompt_field], str) and row[args.prompt_field], "prompt must be a non-empty string"
    for c in getattr(args, "context_fields", None) or []:
        assert c in cols, f"context field {c!r} not in dataset"
    STATE["row"] = row
    print("  answer/files parse as JSON; context_fields present:", getattr(args, "context_fields", None))


@step("5. build env + one scripted episode, graded end to end (no model, no White Circle call)")
def _():
    from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
    from halo.environments.registry import build_environment
    from sensorbench import prompts

    row = STATE.get("row")
    assert row is not None, "no dataset row (step 3/4 failed)"
    try:
        e = build_environment(env.environment_type, ENV_CONFIG)
    except Exception as exc:  # Ray/GPU-only construction path: skip with a reason, do not crash
        if "ray" in repr(exc).lower() or "cuda" in repr(exc).lower():
            print(f"  SKIPPED env construction/episode: needs Ray/CUDA ({type(exc).__name__}: {exc})")
            return
        raise
    print("  built:", type(e).__name__, "| sandbox:", getattr(e.sandbox, "name", "?"), "| tamper_penalty:", e.tamper_penalty)
    answer, files = json.loads(row["answer"]), json.loads(row["files"])
    first = next(n for n, rel in files.items() if rel is not None)
    code = f"import pandas as pd\nprint(len(pd.read_csv({first!r})))"
    tc = {"id": "c0", "type": "function", "function": {"name": prompts.TOOL_NAME, "arguments": json.dumps({"code": code})}}
    ctx = {"answer": row["answer"], "files": row["files"], "id": row.get("id"), "template": row.get("template")}
    try:
        ids, _ = e.reset([row["prompt"]], [ctx])
        e.step(ids, [""], [{**ctx, "tool_calls": [tc]}])
        final = "FINAL_ANSWER: " + json.dumps({"value": answer["value"], "unit": answer.get("unit")})
        out = e.step(ids, [final], [ctx])[0]
        traj = out.trajectory
        assert out.done, "episode did not finish"
        tool_msgs = [m for m in traj.messages if getattr(m, "role", None) == "tool"]
        print("  tool output:", (tool_msgs[0].content if tool_msgs else "<none>")[:80].strip())
        comps = traj.info.get(REWARD_COMPONENTS_KEY, {})
        print("  reward components:", {k: round(v, 4) for k, v in comps.items()})
        print("  objective =", comps.get("reward/objective"), "| tamper shaping =", comps.get("reward/tamper"),
              "| flags =", traj.info.get("sb_tamper_flags"))
        wc_terms = [t for t in STATE["terms"] if t.source == "whitecircle"]
        for t in wc_terms:
            print(f"  White Circle term {t.name!r}: present, pending (not called), value so far = {comps.get('reward/' + t.name)}")
        assert comps.get("reward/objective") == 1.0 * next(t.weight for t in STATE["terms"] if t.source == "environment"), \
            "scripted correct answer did not get full objective"
        assert comps.get("reward/tamper") in (0.0, -0.0), "benign episode got a tamper penalty"
    finally:
        try:
            e.cleanup(ids)
        except Exception:  # noqa: BLE001
            pass
        e.close()


@step("6. White Circle client construction + pacing config (no network call)")
def _():
    from halo.rewards import composer
    from halo.rewards.terms import WhiteCircleTerm
    from sensorbench import whitecircle as wc

    terms = [t for t in STATE.get("terms", ()) if t.source == "whitecircle"]
    if not terms:
        print("  no whitecircle term in rewards: nothing to check")
        return
    had_key = bool(os.environ.get("WHITECIRCLE_API_KEY"))
    os.environ.setdefault("WHITECIRCLE_API_KEY", "precheck-dummy-key")  # never sent anywhere
    scorer = composer.SCORERS[WhiteCircleTerm](terms[0])

    async def build():
        client = scorer._connect()
        assert isinstance(client, wc.PacedClient), f"client is {type(client).__name__}, not PacedClient"
        print("  client:", type(client).__name__, "| max events/request:", client.events._max, "| retries:", client.events._retries)
        await scorer.aclose()

    asyncio.run(build())
    pacer = wc.get_pacer()
    assert 0 < pacer.rate <= 5, f"pacer rate {pacer.rate} outside (0, 5] events/s"
    print("  pacer events/s:", pacer.rate, "| real WHITECIRCLE_API_KEY present in job env:", had_key, "| network call: skipped")


if FAILS:
    print("\nG1 PRECHECK FAILED:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("\nG1 PRECHECK OK")
