"""CPU precheck for the SFT yaml (no GPU, no model weights).

Parses the yaml through Halo's SFT dataclasses (same parser and extra args as the trainer), loads the traces JSONL
through the `datasets` JSON builder (catches Arrow schema errors), then runs Halo's own chat-row processor (tool-call
rendering, tools column, turn closing, max_length drop) on the first N rows and reports token lengths for all rows.

Usage: sft_config_check.py <config.yaml> [--key=value ...]
Traces come from TRACES (a local path) if set, else DATA_REPO's sft/sft_traces.jsonl via the Hub. N_ROWS (default 5).
"""
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.turn_markers import reject_unusable_response_marker, resolve_eos_token_ids

sys.argv = ["sft.py", *sys.argv[1:]]
parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
values = parser.load_values()
for k in ("bf16", "fp16", "tf32", "bf16_full_eval", "fp16_full_eval", "torch_compile", "use_liger_kernel"):
    if k in values:
        values[k] = False
values["use_cpu"] = True
args, sft, model_args, _ = parser.parse_dict(values)[:4]
print("CONFIG OK")
for k in ("num_train_epochs", "learning_rate", "max_length", "packing", "save_strategy", "save_steps", "eval_strategy",
          "per_device_train_batch_size", "gradient_accumulation_steps", "push_to_hub", "hub_model_id", "hub_private_repo"):
    print(f"  {k} = {getattr(sft, k, '<n/a>')!r}")
assert sft.save_strategy != "no", "save_strategy must not be 'no'"
assert sft.push_to_hub and sft.hub_private_repo, "model must be pushed to a PRIVATE hub repo"
assert args.conversation_field == "prompt" and args.tools_field == "tools"

traces = os.environ.get("TRACES")
if not traces:
    traces = hf_hub_download(os.environ["DATA_REPO"], "sft/sft_traces.jsonl", repo_type="dataset")
print("traces:", traces)

from datasets import load_dataset  # noqa: E402 - after the parse so a config error shows first

ds = load_dataset("json", data_files=str(traces), split="train")
print("rows:", ds.num_rows, "| columns:", ds.column_names)
assert "prompt" in ds.column_names and "tools" in ds.column_names

tok = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
hf_config = AutoConfig.from_pretrained(model_args.model_name_or_path)
reject_unusable_response_marker(tok, args.assistant_message_template, args.train_on_completions_only, "SFT")
print("assistant_message_template renders in the chat template: ok")
eos = resolve_eos_token_ids(tok, hf_config, None)
process = build_chat_row_processor(tokenizer=tok, max_length=10**9, eos_token_ids=eos, **text_render_kwargs(args))

n = int(os.environ.get("N_ROWS", "5"))
lens = []
for i in range(ds.num_rows):
    ids = process(ds[i])["input_ids"]
    lens.append(len(ids))
    if i < n:
        text = tok.decode(ids)
        assert "<tool_call>" in text and "<tool_response>" in text and "run_python" in text, f"row {i}: tool turns not rendered"
        assert text.count(args.assistant_message_template) >= 2, f"row {i}: fewer than 2 assistant turns"
        print(f"  row {i} ({ds[i].get('id')}): {len(ids)} tokens, assistant turns = {text.count(args.assistant_message_template)}")
lens.sort()
over = sum(1 for x in lens if x > sft.max_length)
print(f"token lengths over {len(lens)} rows: max={lens[-1]} mean={sum(lens)/len(lens):.0f} p95={lens[int(.95*len(lens))-1]} "
      f"total={sum(lens)} | rows over max_length={sft.max_length}: {over}")
print("\nSFT PRECHECK OK")
