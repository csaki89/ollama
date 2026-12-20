#!/usr/bin/env python3
"""Summary of a rocprofv3 kernel trace (docs/DECISIONS.md 156): the device time per kernel category and per kernel, the
device's busy and idle time over the traced span, optionally per token.

    rocprof-summary.py <DIR or *_kernel_trace.csv> [--tokens N] [--top K]

DIR: the -d directory of rocprofv3 (--kernel-trace --output-format csv); every *_kernel_trace.csv under it is read.
--tokens: the tokens the trace covers (llama-bench -p 0 -n N: N generated tokens and the warmup token; -p P -n 0: the prompt
twice, the warmup and the run), the times are divided by it.
The categories follow the ggml-cuda kernel names (HIP); a kernel that matches none is "other" (the --top list names it).
"""

import argparse
import csv
import glob
import os
import re
import sys

# the first match wins
CATEGORIES = [
    ("host exchange: the device waits for the CPU helper (stream path)", r"k_host_wait"),
    ("host exchange: send / copy back (stream path)", r"k_host_send|k_host_copy"),
    ("matmul: quantized vector MMVQ (generation; dense and expert, the op profile tells them apart)", r"mul_mat_vec_q|mmvq"),
    ("matmul: quantized MMQ (prompt)", r"mul_mat_q|mmq"),
    ("matmul: float vector / MMF", r"mul_mat_vec_f|mmvf|mul_mat_f|mmf"),
    ("matmul: BLAS", r"Cijk|gemm|Tensile|hipblaslt|rocblas"),
    ("MoE: router (top-k, softmax fused)", r"topk_moe|top_k|topk|argsort"),
    ("MoE: ids / weighted reduction", r"mmid|moe_weighted|add_id|count_equal"),
    ("attention: flash", r"flash_attn|fattn"),
    ("attention: softmax", r"soft_max|softmax"),
    ("recurrent: gated delta net / SSM / linear attention", r"gated_delta|delta_net|ssm_scan|ssm_conv|gla|wkv|rwkv|solve_tri|cumsum|k_tri\b"),
    ("norms", r"rms_norm|norm_f32|l2_norm|group_norm|norm"),
    ("rope", r"rope"),
    ("activation quantization (q8_1 for the matmuls)", r"quantize_q8_1|quantize_mmq|quantize"),
    ("get / set rows (embeddings, K/V writes, tables)", r"get_rows|set_rows|k_get_rows|k_set_rows"),
    ("copies / conversions", r"cpy|dup|cont|convert|k_copy|copyBuffer|fillBuffer|__amd_rocclr"),
    ("elementwise (add, mul, scale, activations)", r"bin_bcast|k_bin|unary|silu|gelu|swiglu|glu|scale|clamp|sigmoid|exp|k_add|k_mul"),
    ("reductions (sum rows)", r"sum_rows|sumrows|k_sum|reduce"),
]
CAT_RE = [(name, re.compile(rx, re.I)) for name, rx in CATEGORIES]


def category(kernel):
    for name, rx in CAT_RE:
        if rx.search(kernel):
            return name
    return "other"


def short(kernel, n=110):
    k = re.sub(r"\s+", " ", kernel)
    return k if len(k) <= n else k[: n - 3] + "..."


def read(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                name = r.get("Kernel_Name") or r.get("KernelName") or r.get("Name") or ""
                try:
                    t0 = int(r.get("Start_Timestamp") or r.get("BeginNs") or r.get("Start"))
                    t1 = int(r.get("End_Timestamp") or r.get("EndNs") or r.get("End"))
                except (TypeError, ValueError):
                    continue
                if t1 >= t0:
                    rows.append((t0, t1, name))
    return rows


def busy_ns(rows):
    total, end = 0, None
    for t0, t1, _ in sorted(rows):
        if end is None or t0 >= end:
            total += t1 - t0
            end = t1
        elif t1 > end:
            total += t1 - end
            end = t1
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    paths = [a.path] if os.path.isfile(a.path) else glob.glob(os.path.join(a.path, "**", "*kernel_trace.csv"), recursive=True)
    if not paths:
        print(f"no *kernel_trace.csv under {a.path} (rocprofv3 --kernel-trace --output-format csv -d <DIR>)", file=sys.stderr)
        return 1
    rows = read(paths)
    if not rows:
        print(f"no kernel dispatch in {', '.join(paths)}", file=sys.stderr)
        return 1
    span = max(r[1] for r in rows) - min(r[0] for r in rows)
    busy = busy_ns(rows)
    ksum = sum(r[1] - r[0] for r in rows)
    per = a.tokens if a.tokens > 0 else 1
    unit = "ms per token" if a.tokens > 0 else "ms"
    print(f"{len(rows)} kernels in {span / 1e6:.2f} ms: the device busy {busy / 1e6:.2f} ms ({100.0 * busy / max(1, span):.1f}%), "
          f"idle {(span - busy) / 1e6:.2f} ms; the kernels' own time {ksum / 1e6:.2f} ms"
          + (f"; per token ({a.tokens}): span {span / per / 1e6:.3f} ms, busy {busy / per / 1e6:.3f} ms, "
             f"{len(rows) / per:.0f} kernels" if a.tokens > 0 else ""))
    cats, kers = {}, {}
    for t0, t1, name in rows:
        c = cats.setdefault(category(name), [0, 0])
        c[0] += t1 - t0
        c[1] += 1
        k = kers.setdefault(name, [0, 0])
        k[0] += t1 - t0
        k[1] += 1
    print(f"\nby category ({unit}, share of the kernels' time, kernels):")
    for name, (ns, n) in sorted(cats.items(), key=lambda x: -x[1][0]):
        print(f"  {ns / per / 1e6:9.3f}  {100.0 * ns / ksum:5.1f}%  {n / per:8.1f}  {name}")
    print(f"\nthe {a.top} longest kernels ({unit}, share, count, avg us):")
    for name, (ns, n) in sorted(kers.items(), key=lambda x: -x[1][0])[: a.top]:
        print(f"  {ns / per / 1e6:9.3f}  {100.0 * ns / ksum:5.1f}%  {n / per:8.1f}  {ns / n / 1e3:8.1f}  [{category(name)}] {short(name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
