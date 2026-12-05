"""Apply Halo's torch gated chunk backward (commits b88c7fa6, 67a433bb) to an image's installed halo.

Usage: python patch_torch_gated_backward.py <src_halo_dir> <dst_halo_dir>

Copies kernels/gated_delta_backward.py and registers it from apply_fla_launch_options, the one
function that calls it in Halo's own tree. Idempotent. Fails loud if an anchor is missing.
"""

import ast
import shutil
import sys
from pathlib import Path

MODULE = "kernels/gated_delta_backward.py"
IMPORT_LINE = "from halo.kernels.gated_delta_backward import register_torch_gated_backward"
CALL_LINE = "    register_torch_gated_backward()"
FUNC = "apply_fla_launch_options"


def find_function_file(dst: Path) -> Path:
    hits = []
    for path in dst.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        if any(isinstance(n, ast.FunctionDef) and n.name == FUNC for n in tree.body):
            hits.append(path)
    if len(hits) != 1:
        raise SystemExit(f"expected one file defining {FUNC} under {dst}, found {hits}")
    return hits[0]


def patch_file(path: Path) -> None:
    source = path.read_text()
    if CALL_LINE.strip() in source:
        print(f"already patched: {path}")
        return
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=str(path))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == FUNC)
    body = func.body
    first = body[1] if (isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                        and isinstance(body[0].value.value, str)) else body[0]
    top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not top_imports:
        raise SystemExit(f"no top-level imports in {path} to anchor the new import")
    # Insert the call first (later line), then the import (earlier line), so indices stay valid.
    lines.insert(first.lineno - 1, CALL_LINE + "\n")
    last_import_end = max(n.end_lineno for n in top_imports)
    lines.insert(last_import_end, IMPORT_LINE + "\n")
    path.write_text("".join(lines))
    print(f"patched: {path}")


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    target = dst / MODULE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / MODULE, target)
    print(f"copied: {target}")
    patch_file(find_function_file(dst))


if __name__ == "__main__":
    main()
