# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## State

- `allgather.py`: `allgather_ring`, `allgather_recursive_doubling`, `allgather_swing` (each takes this rank's 1-D chunk, returns the p*n gathered tensor) plus an `ALGOS` dict for the benchmark harness. `__main__` is the correctness self-check (p = 2..16, several chunk sizes).
- Not done yet: Broadcast, benchmark harness, plots, bonus.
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
