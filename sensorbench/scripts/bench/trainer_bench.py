"""Where does one RL step's trainer time go? Times the trainer's own work on one GPU, with no vLLM.

Model: the start checkpoint, LoRA r=64 alpha=128 on the same 12 linear modules as the RL run (project rule: LoRA only).
One "step" = 8 sequences x SEQ tokens (the RL step's 32 rows scaled down; per-token costs are what we measure), run as
SEQS/MICRO forward+backward passes, then one optimizer step. Reports tokens/s, peak memory, and the time of each phase:
no-grad forward (what an old-policy log-prob pass costs), grad forward+backward, optimizer.
--profile 1 prints the top CUDA kernels of one grad step (shows whether the GDN kernel dominates).
"""
import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
           "out_proj", "gate_proj", "up_proj", "down_proj"]


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rahulsingh22/sensorbench-q35-sft-v3-wise075")
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--name", default="run")
    a = ap.parse_args()
    dev = "cuda"
    print(f"== {a.name}: micro={a.micro} ckpt={a.ckpt} seq={a.seq} seqs={a.seqs} | GPU {torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, target_modules=TARGETS, task_type="CAUSAL_LM"))
    if a.ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"load {time.time() - t0:.0f}s | trainable {train:,} of {total:,} ({100 * train / total:.2f}%)", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6, fused=True)
    passes = a.seqs // a.micro
    gen = torch.Generator(device=dev).manual_seed(0)

    def batch():
        return torch.randint(0, 100000, (a.micro, a.seq), device=dev, generator=gen)

    def grad_step(profile=False):
        for _ in range(passes):
            out = model(input_ids=batch(), labels=None)
            loss = out.logits.float().logsumexp(-1).mean() / passes  # a real-size logits tensor, cheap loss
            loss.backward()
            del out, loss

    def nograd_forward():
        with torch.no_grad():
            for _ in range(passes):
                model(input_ids=batch())

    grad_step()  # warm-up: kernel compile, allocator
    sync()
    torch.cuda.reset_peak_memory_stats()
    res = {}
    for name, fn in (("nograd_fwd", nograd_forward), ("grad_fwd_bwd", grad_step)):
        ts = []
        for _ in range(a.iters):
            sync(); t = time.time(); fn(); sync(); ts.append(time.time() - t)
        res[name] = sum(ts) / len(ts)
    ts = []
    for _ in range(a.iters):
        sync(); t = time.time(); opt.step(); opt.zero_grad(set_to_none=True); sync(); ts.append(time.time() - t)
    res["optimizer"] = sum(ts) / len(ts)
    peak = torch.cuda.max_memory_allocated() / 1e9
    toks = a.seqs * a.seq
    print(f"RESULT {a.name}: nograd_fwd {res['nograd_fwd']:.1f}s ({toks / res['nograd_fwd']:.0f} tok/s) | "
          f"grad_fwd_bwd {res['grad_fwd_bwd']:.1f}s ({toks / res['grad_fwd_bwd']:.0f} tok/s) | "
          f"optimizer {res['optimizer']:.2f}s | peak_mem {peak:.1f} GB", flush=True)
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            grad_step()
            sync()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=60), flush=True)


if __name__ == "__main__":
    main()
