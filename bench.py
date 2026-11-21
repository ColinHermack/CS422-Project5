"""Benchmark harness: times every AllGather/Broadcast algorithm the same way,
writes results/results.csv + results/meta.json, then plots to plots/.

    python bench.py              # full run (adapts to this machine), then plot
    python bench.py --quick      # smoke run, under a minute
    python bench.py --plot-only  # replot from results/results.csv

Message size = total bytes: the full gathered buffer for AllGather (each rank
contributes size/p), the broadcast buffer for Broadcast.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import allgather
import broadcast
from allgather import LOOPBACK, free_port

KB, MB, GB = 1 << 10, 1 << 20, 1 << 30
COLLECTIVES = {"allgather": allgather.ALGOS, "broadcast": broadcast.ALGOS}
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, PLOTS = os.path.join(HERE, "results"), os.path.join(HERE, "plots")
CSV_PATH, META_PATH = os.path.join(RESULTS, "results.csv"), os.path.join(RESULTS, "meta.json")
FIELDS = ["sweep", "collective", "algo", "p", "bytes", "median_s", "min_s", "max_s", "iters"]
PROC_BASELINE = 300 * MB  # ponytail: rough per-process torch footprint; tune via --max-size if the probe is off


def probe():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return cores, mem


def pow2_floor(x):
    return 1 << (x.bit_length() - 1)


def size_cap(p, mem, hard_cap):
    """Largest power-of-two size whose p processes fit in half of RAM.
    3x covers the output buffer, Swing's send/recv temporaries, and gloo copies."""
    m = hard_cap
    while m > KB and p * (3 * m + PROC_BASELINE) > mem // 2:
        m //= 2
    return m


def pow2_range(lo, hi):
    out = []
    while lo <= hi:
        out.append(lo)
        lo *= 2
    return out


def make_input(collective, p, rank, nbytes):
    if collective == "allgather":
        return torch.full((nbytes // p,), rank, dtype=torch.uint8)
    return torch.full((nbytes,), 1 if rank == 0 else 0, dtype=torch.uint8)


def time_point(fn, t, warmup, min_iters, max_iters, budget_s):
    """Completion time per iteration = slowest rank's elapsed time. All ranks see
    the same reduced values, so they all stop on the same iteration."""
    for _ in range(warmup):
        fn(t)
    times = []
    while len(times) < max_iters and (len(times) < min_iters or sum(times) < budget_s):
        dist.barrier()
        t0 = time.perf_counter()
        fn(t)
        dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
        dist.all_reduce(dt, op=dist.ReduceOp.MAX)  # measurement only, not the algorithm
        times.append(dt.item())
    return times


def worker(rank, p, port, jobs, timing):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", LOOPBACK)
    torch.set_num_threads(1)  # ranks already fill the cores; avoid intra-op oversubscription
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=p)
    try:
        # Spin-up pass so the first timed algo does not pay process/CPU cold-start costs.
        for collective, algo in dict.fromkeys((c, a) for _, c, a, _ in jobs):
            time_point(COLLECTIVES[collective][algo], make_input(collective, p, rank, 64 * KB),
                       warmup=0, min_iters=3, max_iters=1000, budget_s=0.3)
        for sweep, collective, algo, nbytes in jobs:
            fn = COLLECTIVES[collective][algo]
            t = make_input(collective, p, rank, nbytes)
            times = time_point(fn, t, **timing)
            if rank == 0:
                with open(CSV_PATH, "a", newline="") as f:
                    csv.writer(f).writerow([sweep, collective, algo, p, nbytes,
                                            statistics.median(times), min(times), max(times), len(times)])
                print(f"  p={p:2d} {collective:9s} {algo:18s} {fmt_bytes(nbytes):>6s} "
                      f"{statistics.median(times) * 1e3:9.3f} ms ({len(times)} iters)", flush=True)
    finally:
        dist.destroy_process_group()


def plan_jobs(args, mem):
    """Returns {p: [(sweep, collective, algo, bytes), ...]} so each p is one spawn."""
    jobs = defaultdict(list)
    sp = args.size_ranks
    for nbytes in pow2_range(KB, size_cap(sp, mem, args.max_size)):
        for collective, algos in COLLECTIVES.items():
            for algo in algos:
                jobs[sp].append(("size", collective, algo, nbytes))
    for collective, algos in COLLECTIVES.items():
        for p in range(2, args.max_ranks + 1):
            nbytes = min(args.fixed_size, size_cap(p, mem, args.max_size))
            for algo in algos:
                if p & (p - 1) and algo in ("recursive_doubling", "swing"):
                    continue  # power-of-two p only; ring and the trees run at every p
                jobs[p].append(("ranks", collective, algo, nbytes))
    return jobs


def run(args):
    cores, mem = probe()
    if args.max_ranks is None:
        args.max_ranks = max(8, pow2_floor(cores)) if not args.quick else 4
    if args.size_ranks is None:
        args.size_ranks = min(8, args.max_ranks)
    if args.size_ranks & (args.size_ranks - 1):
        sys.exit("--size-ranks must be a power of two (recursive doubling and Swing need it)")
    timing = dict(warmup=1, min_iters=3, max_iters=3, budget_s=0) if args.quick else \
        dict(warmup=2, min_iters=3, max_iters=20, budget_s=1.0)
    jobs = plan_jobs(args, mem)

    meta = dict(host=platform.node(), platform=platform.platform(), processor=platform.processor(),
                cores=cores, mem_gb=round(mem / GB, 1), torch=torch.__version__,
                max_ranks=args.max_ranks, size_ranks=args.size_ranks, fixed_size=args.fixed_size,
                size_cap={p: size_cap(p, mem, args.max_size) for p in sorted(jobs)}, timing=timing,
                quick=args.quick)
    print(json.dumps(meta, indent=2))
    if args.max_ranks > cores:
        print(f"WARNING: up to {args.max_ranks} ranks on {cores} cores; large-p timings are oversubscribed")
    capped = {p: c for p, c in meta["size_cap"].items() if c < args.max_size}
    if capped:
        print(f"WARNING: message size capped by RAM: {({p: fmt_bytes(c) for p, c in capped.items()})}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)
    start = time.time()
    for p in sorted(jobs):
        print(f"p={p}: {len(jobs[p])} points", flush=True)
        mp.spawn(worker, args=(p, free_port(), jobs[p], timing), nprocs=p)
    print(f"benchmark done in {time.time() - start:.0f}s")


def fmt_bytes(n):
    for unit, scale in (("GB", GB), ("MB", MB), ("KB", KB)):
        if n >= scale:
            return f"{n // scale}{unit}"
    return f"{n}B"


# Validated categorical slots 1-3 (dataviz reference palette, light mode); markers
# give a second, non-color channel for print and color-vision deficiency.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullLocator

    class PlainLog(LogFormatterSciNotation):
        """matplotlib's log tick thinning, but '0.5' instead of '5x10^-1'."""
        def __call__(self, x, pos=None):
            return f"{x:g}" if super().__call__(x, pos) else ""

    with open(META_PATH) as f:
        meta = json.load(f)
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    host = f"{meta['cores']} cores, {meta['mem_gb']} GB RAM, torch {meta['torch']} gloo"
    os.makedirs(PLOTS, exist_ok=True)

    for collective, algos in COLLECTIVES.items():
        for sweep, xkey in (("size", "bytes"), ("ranks", "p")):
            pts = [r for r in rows if r["sweep"] == sweep and r["collective"] == collective]
            if not pts:
                continue
            fig, ax = plt.subplots(figsize=(7, 4.5))
            xs_all = set()
            for i, algo in enumerate(algos):
                rs = sorted((r for r in pts if r["algo"] == algo), key=lambda r: int(r[xkey]))
                x = [int(r[xkey]) for r in rs]
                med, lo, hi = ([float(r[k]) * 1e3 for r in rs] for k in ("median_s", "min_s", "max_s"))
                xs_all.update(x)
                ax.plot(x, med, color=COLORS[i], marker=MARKERS[i], markersize=6, linewidth=2,
                        label=algo.replace("_", " "))
                ax.fill_between(x, lo, hi, color=COLORS[i], alpha=0.15, linewidth=0)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(PlainLog())
            ax.yaxis.set_minor_formatter(PlainLog(minor_thresholds=(2, 0.5)))  # label minors only on narrow ranges
            xs = sorted(xs_all)
            if sweep == "size":
                ticks = xs[::2]
                ax.set_xlabel("message size (total bytes)")
                labels = [fmt_bytes(x) for x in ticks]
                fixed = f"p = {pts[0]['p']} ranks"
            else:
                ticks = xs
                ax.set_xlabel("number of ranks (p)")
                labels = [str(x) for x in ticks]
                sizes = {int(r["bytes"]) for r in pts}
                fixed = "message size = " + ", ".join(fmt_bytes(s) for s in sorted(sizes))
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels(labels)
            ax.set_ylabel("completion time (ms, median; band = min to max)")
            ax.set_title(f"{'AllGather' if collective == 'allgather' else 'Broadcast'} "
                         f"completion time vs {'message size' if sweep == 'size' else 'ranks'}  ({fixed})",
                         fontsize=11)
            ax.text(0, -0.16, host, transform=ax.transAxes, fontsize=8, color="#666666")
            ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(frameon=False)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(PLOTS, f"{collective}_vs_{sweep}.{ext}"), dpi=150)
            plt.close(fig)
            print(f"wrote plots/{collective}_vs_{sweep}.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke run: p<=4, sizes<=64KB, 3 iters")
    ap.add_argument("--plot-only", action="store_true", help="replot from existing results")
    ap.add_argument("--max-ranks", type=int, help="largest p in the rank sweep (default: max(8, pow2 <= cores))")
    ap.add_argument("--size-ranks", type=int, help="fixed p for the size sweep (default: 8)")
    ap.add_argument("--max-size", type=int, help="largest message size in bytes (default: 64MB, lowered to fit RAM)")
    ap.add_argument("--fixed-size", type=int, help="message size in bytes for the rank sweep (default: 1MB)")
    a = ap.parse_args()
    a.max_size = a.max_size or (64 * KB if a.quick else 64 * MB)
    a.fixed_size = a.fixed_size or (64 * KB if a.quick else MB)
    if not a.plot_only:
        run(a)
    plot()
