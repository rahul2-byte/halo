"""Is fla's Triton gated chunk backward (chunk_bwd_dqkwg) correct on this GPU? Compare it with Halo's torch reference
(halo/kernels/gated_delta_backward.py) on the same random inputs. Run inside the trainer image on the GPU under test.

Prints one line per output: max abs diff and relative error (max abs diff / max abs of the reference). Exit 1 when any
output's relative error exceeds TOL. The torch reference is the fp32 math; fla's Triton kernel runs in bf16 or fp32 by
input dtype, so TOL is loose enough for bf16 and fails on a real kernel bug (the Hopper dk/dg corruption, fla #640).
"""
import inspect
import sys

import torch
from fla.ops.common import chunk_o as fla_chunk_o

from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch

TOL = 2e-2
CASES = [
    dict(B=1, T=512, H=4, K=64, V=64),      # small: fast, catches indexing bugs
    dict(B=1, T=2048, H=16, K=128, V=128),  # the Qwen3.5 GDN shape class (16 value heads, 128-dim)
]


def make_inputs(B, T, H, K, V, device, dtype, seed=0):
    g_ = torch.Generator(device=device).manual_seed(seed)
    r = lambda *s: torch.randn(*s, device=device, generator=g_, dtype=torch.float32).mul(0.1).to(dtype)
    NT = T // 64
    gate = -torch.rand(B, T, H, device=device, generator=g_).mul(0.05)
    g = gate.view(B, NT, 64, H).cumsum(2).reshape(B, T, H).float()  # chunk-local cumulative log-gate
    return dict(q=r(B, T, H, K), k=r(B, T, H, K), v=r(B, T, H, V), do=r(B, T, H, V),
                h=r(B, NT, H, K, V), dh=r(B, NT, H, K, V), w=r(B, T, H, K), dv=r(B, T, H, V), g=g.to(dtype), scale=K ** -0.5)


def flatten(out):
    if isinstance(out, dict):
        return [(k, out[k]) for k in out if torch.is_tensor(out[k])]
    if isinstance(out, (tuple, list)):
        return [(f"out{i}", t) for i, t in enumerate(out) if torch.is_tensor(t)]
    raise TypeError(f"unexpected output {type(out)}")


def main():
    if not torch.cuda.is_available():
        sys.exit("needs a GPU")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"device {name} sm_{cap[0]}{cap[1]} | fla IS_NVIDIA_HOPPER={fla_chunk_o.IS_NVIDIA_HOPPER} "
          f"TRITON_ABOVE_3_4_0={fla_chunk_o.TRITON_ABOVE_3_4_0} TRITON_ABOVE_3_7_1={fla_chunk_o.TRITON_ABOVE_3_7_1}")
    print("fla signature:", inspect.signature(fla_chunk_o.chunk_bwd_dqkwg))
    failed = False
    for case in CASES:
        for dtype in (torch.float32, torch.bfloat16):
            inp = make_inputs(**case, device="cuda", dtype=dtype)
            # dv is an input: the reference returns dw only when dv is given (as fla's backward passes it).
            kw = dict(q=inp["q"], k=inp["k"], v=inp["v"], do=inp["do"], h=inp["h"], dh=inp["dh"], w=inp["w"],
                      dv=inp["dv"], g=inp["g"], g_gamma=None, scale=inp["scale"], chunk_size=64)
            ref = dict(flatten(chunk_bwd_dqkwg_torch(**kw)))
            try:
                tri = dict(flatten(fla_chunk_o.chunk_bwd_dqkwg(**kw)))
            except TypeError as exc:
                print(f"{case} {dtype}: fla call failed ({exc}); signature above")
                failed = True
                continue
            for key in ref:
                if key not in tri:
                    print(f"{case} {dtype} {key}: missing from fla output"); failed = True; continue
                a, b = tri[key].float(), ref[key].float()
                diff = (a - b).abs().max().item()
                rel = diff / max(b.abs().max().item(), 1e-12)
                bad = rel > TOL or not torch.isfinite(a).all()
                failed |= bad
                print(f"{case} {str(dtype)[6:]:9s} {key:4s} max_abs={diff:.3e} rel={rel:.3e} {'FAIL' if bad else 'ok'}")
    print("RESULT", "FAIL" if failed else "PASS", "on", name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
