"""CPU-safe G1 precheck (no GPU, no Ray cluster, no White Circle call, no model).

Parses the YAML through Halo's env-arm dataclasses, then catches what would crash the trainer at startup:
env import/registration, reward-term parsing, env construction, one scripted episode graded end to end, dataset columns.
Needs DATA_REPO (+ HF_TOKEN) in the job env for steps 3-4. Exits non-zero on any failure; prints G1 PRECHECK OK at the end.

Usage: config_check.py <config.yaml> [--key=value ...]   (the SAME extra args the trainer gets are parsed here)
Network-group mode (HF_NETWORK_GROUP_PREFIX set, or SB_NETWORK_GROUP=1): the effective rollout server URL must not be
localhost, and the online-only --vllm_server_host/--vllm_server_port must not be used (the env arm ignores them).
Served-vLLM facts the offline checks compare against: SERVED_MODEL, VLLM_MAX_MODEL_LEN (default 32768).
"""
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.config_validation import reject_unsupported_args
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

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
args, env, async_cfg, grpo, model_args = out[0], out[1], out[2], out[3], out[4]
# The refusals scripts/training/grpo/environmental.py makes after parsing; the same helper and message, so a field the
# trainer rejects fails here too (text_only_model did pass this check before).
reject_unsupported_args("Environmental GRPO", text_only_model=args.text_only_model)
# LoRA is mandatory for every training run (project rule): the resolved config must turn it on with r=64, alpha=128.
if not model_args.use_peft or model_args.lora_r != 64 or model_args.lora_alpha != 128:
    raise SystemExit(f"LoRA required: use_peft={model_args.use_peft} lora_r={model_args.lora_r} "
                     f"lora_alpha={model_args.lora_alpha} (need use_peft true, r 64, alpha 128)")
print("  RESOLVED LoRA: use_peft =", model_args.use_peft, "| r =", model_args.lora_r, "| alpha =", model_args.lora_alpha,
      "| target_modules =", sorted(model_args.lora_target_modules))
# Dry run on the meta device (no weights loaded): count the parameters the trainer would train.
with torch.device("meta"):
    _base = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_args.model_name_or_path))
_total = sum(p.numel() for p in _base.parameters())
_peft = get_peft_model(_base, LoraConfig(r=model_args.lora_r, lora_alpha=model_args.lora_alpha,
                                         target_modules=list(model_args.lora_target_modules), task_type="CAUSAL_LM"))
_train = sum(p.numel() for p in _peft.parameters() if p.requires_grad)
print(f"  LoRA DRY RUN trainable params: {_train:,} of {_total:,} total ({100 * _train / _total:.2f}%)")
if not 0.005 < _train / _total < 0.05:
    raise SystemExit("trainable fraction outside 0.5%-5%: LoRA is not confining training to the adapters")
if grpo.max_completion_length not in (GRPOConfig.max_completion_length, async_cfg.rollout_max_tokens):
    raise SystemExit(f"max_completion_length={grpo.max_completion_length} is not a knob under Environmental GRPO "
                     f"(each turn uses rollout_max_tokens={async_cfg.rollout_max_tokens})")
print("CONFIG OK")
for k in ("seed", "push_to_hub", "hub_model_id", "hub_private_repo", "save_strategy", "save_steps", "max_steps", "num_generations",
          "per_device_train_batch_size", "gradient_accumulation_steps", "report_to"):
    print(f"  {k} = {getattr(grpo, k, getattr(args, k, '<n/a>'))!r}")
print("  environment_type =", env.environment_type, "| environment_kwargs =", env.environment_kwargs)

# t12all-style options (sensorbench/env.py): fail on a bad value at config time, print the resolved episode shape.
T12_KEYS = ("stateful_sandbox", "prompt_variant", "turn_reminder", "final_answer_on_limit")
if env.environment_type == "sensorbench":
    from sensorbench import prompts as _sbp

    _kw = dict(env.environment_kwargs)
    _bad = []
    if _kw.get("prompt_variant", "default") not in _sbp.PROMPT_VARIANTS:
        _bad.append(f"prompt_variant {_kw.get('prompt_variant')!r} not in {sorted(_sbp.PROMPT_VARIANTS)}")
    for _k in ("stateful_sandbox", "turn_reminder", "final_answer_on_limit"):
        if _k in _kw and not isinstance(_kw[_k], bool):
            _bad.append(f"{_k} must be a YAML boolean, got {_kw[_k]!r}")
    if "max_turns" in _kw:
        _bad.append("max_turns belongs at the top level of the yaml, not in environment_kwargs")
    if _kw.get("turn_reminder") and not _kw.get("final_answer_on_limit") and (env.max_turns or 8) < 2:
        _bad.append("turn_reminder without final_answer_on_limit needs max_turns >= 2")
    if _bad:
        raise SystemExit("CONFIG INVALID (sensorbench options): " + "; ".join(_bad))
    _tool_turns = env.max_turns or 8
    _forced = bool(_kw.get("final_answer_on_limit", False))
    print("  sensorbench episode shape:", {k: _kw.get(k, False if k != "prompt_variant" else "default") for k in T12_KEYS},
          f"| tool turns {_tool_turns} + forced final {int(_forced)} = {_tool_turns + int(_forced)} replies max")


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


@step("0. rollout server URL / weight-sync address (network-group safety)")
def _():
    from urllib.parse import urlparse

    in_ng = bool(os.environ.get("HF_NETWORK_GROUP_PREFIX")) or os.environ.get("SB_NETWORK_GROUP") == "1"
    urls = async_cfg.get_server_urls()
    print("  effective rollout server URL(s):", urls, "| network group mode:", in_ng)
    online_only = {k: values[k] for k in ("vllm_server_host", "vllm_server_port") if values.get(k) not in (None, "")}
    if online_only:
        print(f"  note: {online_only} set; the environmental arm ignores these (it reads rollout_server_url)")
    loopback = ("localhost", "127.", "0.0.0.0", "::1", "[::1]")
    bad = [u for u in urls if (urlparse(u).hostname or "").startswith(loopback)]
    if in_ng:
        assert not bad, (f"rollout server URL(s) {bad} are localhost but the trainer runs in a network group: pass "
                         f"--rollout_server_url=http://<prefix>vllm:8000 (NOT --vllm_server_host/--vllm_server_port, "
                         f"which only the online GRPO arm reads)")
        for cfg_ in async_cfg.rollout_server_configs or []:
            gh = cfg_.get("group_host")
            assert not gh or not str(gh).startswith(loopback), f"group_host {gh!r} is loopback; the vLLM job cannot dial it"
        print("  ok: no loopback server URL. Weight-sync address (VLLM_GROUP_HOST):",
              os.environ.get("VLLM_GROUP_HOST", "<unset here; the trainer job sets it to its own IP on the route to vllm>"))
    elif bad:
        print("  note: localhost URL is fine only when vLLM runs in the same container/host")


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



@step("7. offline replicas of the trainer's rollout-server preflight (tokenizer + template + window; no server)")
def _():
    import importlib.util

    from transformers import AutoTokenizer

    from halo.environments.registry import build_environment

    target = Path("scripts/training/grpo/environmental.py")
    candidates = [Path("/workspace"), Path.cwd(), *Path(__file__).resolve().parents]
    root = next((r for r in candidates if (r / target).exists()), None)
    assert root is not None, f"cannot find {target} under /workspace, cwd or any parent of {__file__}"
    spec = importlib.util.spec_from_file_location("sb_halo_env_script", root / target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # defines functions only; main() runs under __main__ only

    served_model = os.environ.get("SERVED_MODEL", "")
    if served_model:
        assert served_model == model_args.model_name_or_path, (
            f"vLLM serves {served_model!r} but the trainer model is {model_args.model_name_or_path!r}")
        print("  served model == trainer model:", served_model)
    window = int(os.environ.get("VLLM_MAX_MODEL_LEN", "32768"))
    tok = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    try:
        e = build_environment(env.environment_type, ENV_CONFIG)
    except Exception as exc:  # noqa: BLE001
        if "ray" in repr(exc).lower() or "cuda" in repr(exc).lower():
            print(f"  SKIPPED (needs Ray/CUDA): {exc}")
            return
        raise
    try:
        if env.environment_type == "sensorbench":  # the built env must reflect the yaml options
            _kw = dict(env.environment_kwargs)
            _want = _sbp.PROMPT_VARIANTS[_kw.get("prompt_variant", "default")]
            assert e.system_prompt == _want, "env system prompt does not match prompt_variant"
            assert e.max_turns == (env.max_turns or 8) + int(bool(_kw.get("final_answer_on_limit"))), (
                f"env.max_turns {e.max_turns} != yaml max_turns + forced final")
            assert e.turn_reminder == bool(_kw.get("turn_reminder", False))
            assert e.final_answer_on_limit == bool(_kw.get("final_answer_on_limit", False))
            assert e.stateful_sandbox == bool(_kw.get("stateful_sandbox", False))
            _desc = e.get_tools_schema()[0]["function"]["description"]
            _want_desc = (_sbp.TOOL_DESCRIPTION_STATEFUL_V2 if _kw.get("sci_libs") else
                          _sbp.TOOL_DESCRIPTION_STATEFUL if e.stateful_sandbox else _sbp.TOOL_DESCRIPTION)
            assert _desc == _want_desc, "tool description does not match stateful/sci_libs options"
            assert e.sci_libs == bool(_kw.get("sci_libs", False))
            print("  sensorbench env matches yaml options: max_turns", e.max_turns, "| reminder", e.turn_reminder,
                  "| forced final", e.final_answer_on_limit, "| stateful", e.stateful_sandbox)
        mod.verify_rollout_template(async_cfg, e, tok, ())  # thinking-off template, effort levels, carried reasoning
        print("  verify_rollout_template: ok (rollout_thinking =", async_cfg.rollout_thinking, ")")
        kwargs = mod.probe_template_kwargs(async_cfg, e)
        tools = e.get_tools_schema() if not e.TOOLS_ARRIVE_ON_RESET else None
        sends_tools = bool(tools) or e.TOOLS_ARRIVE_ON_RESET
        print("  tools sent to server:", sends_tools, "-> vLLM needs --enable-auto-tool-choice + --tool-call-parser (set in env_grpo_ng.sh)")
        msgs = ([{"role": "system", "content": e.system_prompt}] if e.system_prompt else []) + [{"role": "user", "content": ""}]
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **kwargs)
        overhead = len(tok(text, add_special_tokens=False)["input_ids"])
        single = (getattr(grpo, "max_prompt_length", None) or getattr(args, "max_prompt_length", None) or 0) + overhead + async_cfg.rollout_max_tokens
        worst = (getattr(grpo, "max_prompt_length", None) or getattr(args, "max_prompt_length", None) or 0) + overhead + mod.worst_case_generation(async_cfg, e.max_turns)
        print(f"  prompt overhead {overhead} tok | single turn {single} | worst-case trajectory {worst} | served window {window}")
        assert single <= window, f"one turn ({single}) exceeds vLLM --max-model-len ({window}): the trainer preflight refuses"
        if worst > window:
            print(f"  WARN: worst-case trajectory {worst} > window {window} (preflight only warns)")
        print("  NOT replicable offline: /server_info image identity + VLLM_HALO_PATCHES, moe backend, logprobs-mode, "
              "return-tokens-as-token-ids, strict-tool-calling env, server chat-template identity, NCCL rendezvous, generation-rate probe")
    finally:
        e.close()


if FAILS:
    print("\nG1 PRECHECK FAILED:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("\nG1 PRECHECK OK")
