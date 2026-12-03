"""CPU-safe config validation: parse a YAML through Halo's env-arm dataclasses (no process group, no model load)."""
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments

sys.argv = ["environmental.py", *sys.argv[1:]]
parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments))
out = parser.parse_dict(parser.load_values())
args, env, async_cfg, grpo = out[0], out[1], out[2], out[3]
print("CONFIG OK")
for k in ("seed", "push_to_hub", "hub_model_id", "hub_private_repo", "save_strategy", "save_steps", "max_steps", "num_generations",
          "per_device_train_batch_size", "gradient_accumulation_steps", "report_to"):
    print(f"  {k} = {getattr(grpo, k, getattr(args, k, '<n/a>'))!r}")
print("  environment_type =", env.environment_type, "| environment_kwargs =", env.environment_kwargs)
