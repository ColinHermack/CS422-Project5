# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## State

- `allgather.py`: `allgather_ring`, `allgather_recursive_doubling`, `allgather_swing` (each takes this rank's 1-D chunk, returns the p*n gathered tensor) plus an `ALGOS` dict for the benchmark harness. `__main__` is the correctness self-check (all algos at p = 2, 4, 8; ring also at 3, 5, 6, 7; several chunk sizes). p = 16 is left out because gloo's macOS uv transport intermittently aborts ("Unexpected opcode") with 16 processes.
- `broadcast.py`: `broadcast_binary_tree`, `broadcast_binomial_tree` (each takes a 1-D tensor and `root`, fills it in place with root's data, returns it; any p) plus `ALGOS`. Both share `_tree_bcast` (recv from parent, then send to children one at a time). Binary tree is not pipelined. Self-check: `~/.venvs/cs422-proj5/bin/python broadcast.py` (about 15s).
- `bench.py`: shared harness. Probes cores/RAM, picks max ranks (max(8, pow2 <= cores)) and per-p size cap (fits half of RAM, max 64MB), spawns one gloo group per p, times every algo identically (barrier, per-iter max over ranks, adaptive 3..20 iters / 1s budget, median + min/max). Writes `results/results.csv` + `results/meta.json`, then 4 plots (`plots/{allgather,broadcast}_vs_{size,ranks}.{pdf,png}`). AllGather "message size" = total gathered bytes. Rank sweep runs ring and both trees at every p in 2..max, recursive doubling and Swing at powers of two only. Flags: `--quick` (smoke, ~7s), `--plot-only`, `--max-ranks`, `--size-ranks`, `--max-size`, `--fixed-size`. Full run about 70s on a 10-core/16GB Mac.
- `LOOPBACK` in `allgather.py` picks `lo0` (macOS) or `lo` (Linux) for `GLOO_SOCKET_IFNAME`.
- Swing visits peers farthest first (`swing_peer`), the reverse of reduce-scatter, per Section 3.1.1 of the Swing paper.
- `report.md` builds to `report.pdf` with `pandoc report.md -o report.pdf --pdf-engine=xelatex`. Its code links are pinned to a commit SHA: if code or results change, rerun `bench.py` and update the numbers, line ranges, and SHA.
- Bonus: not doing it. The GitHub repo must be public before submission so graders can open the links.
- venv lives outside OneDrive at `~/.venvs/cs422-proj5` (Python 3.12; the default Python 3.15 has no torch wheels). Setup: `/usr/local/bin/python3.12 -m venv ~/.venvs/cs422-proj5 && ~/.venvs/cs422-proj5/bin/pip install -r requirements.txt`.
- Self-check: `~/.venvs/cs422-proj5/bin/python allgather.py` (about 30s, prints one PASS line per rank count).

## Assignment (CS 422 Project 5: Collective Communication)

Implement collectives with point-to-point ops only. Decision: use PyTorch `torch.distributed` gloo backend with `isend`/`irecv`/`wait` (not MPI in C). Do not use the library's built-in collectives (`all_gather`, `broadcast`).

- AllGather: Ring, Recursive doubling (halving/doubling), Swing
- Broadcast: Binary tree, Binomial tree
- Plots (one for AllGather, one for Broadcast, each in two variants):
  - Completion time vs message size (e.g. 1KB to 64MB), fixed rank count
  - Completion time vs number of ranks (at least up to 8), fixed message size
- Message size may be capped if memory is limited.
- Bonus (optional, graded in person week of Dec 07): 5 machines on one unmanaged L2 switch, ring enforced via routing tables and ARP, verify with `tcpdump`, rerun experiments. Needs groups of 5. Document ring config, verification, and results in report.

## Deliverable

Single PDF on Brightspace, including a GitHub/GitLab repo link with links to relevant functions or line ranges. Due Dec 02, 2026 11:45 PM ET (3 day grace, then 25% off per 24h late).

## Design notes

- Recursive doubling and Swing assume power-of-two rank counts. Plan for that when picking rank counts (2, 4, 8, ...).
- Keep one shared benchmark harness so all algorithms are timed the same way across sizes and rank counts.
