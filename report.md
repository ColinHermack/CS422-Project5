---
title: "CS 422 Assignment 5: Collective Communication"
author:
  - Thanh Bui Minh (tbuiminh)
  - Aaruni Gupta (gupt1066)
  - Rishiraj Behki (rbehki)
  - Pranith Ravella (pravella)
  - Colin Hermack (chermack)
date: November 30, 2026
papersize: letter
geometry: margin=0.8in
fontsize: 10pt
colorlinks: true
urlcolor: blue
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

## AI Use Acknowledgement

Anthropic Claude was used to assist with code generation, testing and
debugging, and drafting and polishing this report. All code, results,
interpretations, and design choices were reviewed and verified by the group.
We understand the submitted work and are prepared to explain the algorithms
and the implementation during evaluation.

Repository: [github.com/ColinHermack/CS422-Project5](https://github.com/ColinHermack/CS422-Project5).
Code links below are pinned to one commit, which holds both the code and the
results shown here.

## 1. Implementation

All algorithms use PyTorch `torch.distributed` with the gloo backend and only
`isend`, `irecv`, and `wait`. No built-in collective is called inside an
algorithm. Let $p$ be the number of ranks and $n$ the size of one rank's chunk.

### 1.1 AllGather

Every step is a simultaneous send and receive, posted together and then waited
on: [`exchange`, lines 18-21](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L18-L21). Each algorithm
gives every rank the $pn$ gathered elements, so each rank receives $(p-1)n$ in
total. The algorithms differ in the number of steps and in who talks to whom.

- **Ring** takes $p-1$ steps. At step $s$, rank $r$ sends block $(r-s) \bmod p$
  to its right neighbor and receives block $(r-s-1) \bmod p$ from its left
  neighbor. It works for any $p$.
  Code: [`allgather_ring`, lines 36-42](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L36-L42).
- **Recursive doubling** takes $\log_2 p$ steps. At step $s$, rank $r$
  exchanges everything it holds ($2^s$ blocks) with rank $r \oplus 2^s$. It
  needs $p$ to be a power of two. The held blocks are always contiguous, so
  nothing is copied before sending.
  Code: [`allgather_recursive_doubling`, lines 45-55](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L45-L55).
- **Swing** takes $\log_2 p$ steps, also with $2^s$ blocks sent at step $s$ and
  $p$ a power of two. With $\rho(k) = \frac{1-(-2)^{k+1}}{3}$
  ($1, -1, 3, -5, \ldots$), the peer of rank $r$ is $r + \rho(k) \bmod p$ if
  $r$ is even and $r - \rho(k) \bmod p$ if $r$ is odd. As in the Swing paper
  (De Sensi et al., NSDI 2024, Section 3.1.1), AllGather uses
  $k = \log_2 p - 1 - s$, so it visits the farthest peer first and the nearest
  last, and the largest transfers travel the shortest distance. For $p = 8$ the
  ring distances are 3, 1, 1. The held blocks are not contiguous, so they are
  packed into one buffer before sending and unpacked after receiving.
  Code: [`swing_peer`, lines 58-61](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L58-L61);
  [`swing_schedule`, lines 64-78](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L64-L78), which computes the
  blocks each rank holds and asserts that no block is received twice and that
  every rank finishes with all blocks;
  [`allgather_swing`, lines 81-92](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L81-L92).

### 1.2 Broadcast

Both algorithms are store-and-forward trees that differ only in the parent and
children of each rank. A rank receives the whole message from its parent, then
sends it to its children one at a time, with no pipelining or segmentation:
[`_tree_bcast`, lines 17-24](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/broadcast.py#L17-L24). Ranks are renumbered so
that the root is 0, and any $p$ and any root work.

- **Binary tree**: rank $v$ has parent $\lfloor (v-1)/2 \rfloor$ and children
  $2v+1$ and $2v+2$.
  Code: [`broadcast_binary_tree`, lines 27-32](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/broadcast.py#L27-L32).
- **Binomial tree**: the parent of $v$ is $v$ with its lowest set bit cleared.
  Its children are $v$ plus each smaller power of two, largest subtree first.
  Code: [`broadcast_binomial_tree`, lines 35-45](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/broadcast.py#L35-L45).

### 1.3 Correctness tests

Running each file directly compares every rank's output with the expected
tensor, for chunk or message lengths of 1, 7, 1024, and $2^{20}$ 64-bit
integers. All checks pass.

- AllGather: all three algorithms at $p = 2, 4, 8$, and ring also at
  $p = 3, 5, 6, 7$. We left out $p = 16$: with 16 processes on one laptop,
  gloo's macOS transport sometimes aborts with an internal "Unexpected opcode"
  error before any output can be compared. Every run up to $p = 8$ passes. Code: [lines 111-130](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/allgather.py#L111-L130).
- Broadcast: both trees at $p = 2, \ldots, 8$ and $16$, with root 0 and root
  $p-1$. Code: [lines 54-74](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/broadcast.py#L54-L74).

## 2. Experimental Method

All ranks are processes on one MacBook Pro (Apple silicon, 10 cores, 16 GB RAM,
PyTorch 2.15.0) and communicate with gloo over the loopback interface. Each
rank is limited to one PyTorch intra-op thread.

- **Message size** is the total size: the full gathered buffer for AllGather
  (each rank contributes a $1/p$ share), and the broadcast buffer for
  Broadcast.
- **Message size sweep**: 1 KB to 64 MB in powers of two, at $p = 8$.
- **Rank sweep**: $p = 2, \ldots, 8$ at 1 MB. Recursive doubling and Swing run
  only at $p = 2, 4, 8$.
- **Completion time**: each iteration starts after a barrier, and its time is
  that of the slowest rank. After 2 warmup iterations we run 3 to 20
  iterations, stopping early once the measured time reaches 1 second. Plots
  show the median, with a band from minimum to maximum. The barrier and the
  maximum use gloo collectives, but only outside the timed region.

Code: [`time_point`, lines 71-84](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/bench.py#L71-L84) (timing),
[`worker`, lines 87-107](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/bench.py#L87-L107) (per-rank loop), and
[`plan_jobs`, lines 110-125](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/bench.py#L110-L125) (both sweeps).
Data: [`results/results.csv`](https://github.com/ColinHermack/CS422-Project5/blob/f1e620a3356f9408a3107254a522d85fe82dc1f3/results/results.csv).

## 3. AllGather Results

![AllGather completion time against message size, p = 8.](plots/allgather_vs_size.pdf){width=72%}

![AllGather completion time against number of ranks, 1 MB total.](plots/allgather_vs_ranks.pdf){width=72%}

**Small messages are dominated by the number of steps.** Up to about 64 KB the
curves are nearly flat. At 1 KB, ring takes 3.48 ms and both recursive doubling
and Swing take 1.49 ms. The ratio of 2.3 matches the ratio of step counts,
7 to 3.

**Large messages favor ring.** The curves cross between 4 MB and 8 MB. At 64 MB
ring takes 362 ms, recursive doubling 444 ms, and Swing 465 ms. All three move
the same number of bytes per rank, so once step count stops mattering the
simplest cost model predicts a tie. We did not measure the cause of ring's
advantage. A likely one is that ring sends one block of 8 MB per step, while
the others send up to 32 MB at once, which is harder on the caches and socket
buffers shared by all ranks.

**Swing closely tracks recursive doubling.** They have the same number of steps
and the same transfer sizes. Swing is 5% slower at 64 MB, which is consistent
with the extra packing and unpacking copies. Swing is designed to shorten paths
on a physical ring or torus. Loopback has no such links and every pair of ranks
is equally far apart, so that benefit cannot appear here.

**Time grows with ranks.** At 1 MB total, going from 2 to 8 ranks raises ring
from 0.97 to 8.18 ms, recursive doubling from 0.96 to 5.89 ms, and Swing from
0.99 to 6.47 ms. The three are within 4% of each other at $p = 2$ and at
$p = 4$, and ring falls behind by $p = 8$, where it needs 7 steps rather than
3. If every link were independent, the per-rank data volume $(p-1)/p$ would
barely grow. Here all ranks share one machine, and the total volume is $p-1$
times the message size, which likely explains the growth of even the
$\log_2 p$ algorithms.

## 4. Broadcast Results

![Broadcast completion time against message size, p = 8.](plots/broadcast_vs_size.pdf){width=72%}

![Broadcast completion time against number of ranks, 1 MB.](plots/broadcast_vs_ranks.pdf){width=72%}

**Binomial is faster for small messages.** At 1 KB and $p = 8$ binary takes
0.68 ms and binomial 0.53 ms, a ratio of 1.28. Counting one send per rank per
round, the binomial tree finishes 8 ranks in 3 rounds. In the binary tree, the
root can serve only one child per round, so the last rank is reached in round
4. The predicted ratio is 1.33.

**The trees nearly tie for large messages.** From 256 KB up the medians differ
by less than 3%: at 64 MB binary takes 482 ms and binomial 470 ms. Either tree
makes exactly $p-1$ full copies of the message. A likely explanation for the
tie is that on one machine these copies compete for the same memory bandwidth,
so total volume matters more than the shape of the tree.

**Time grows roughly linearly with ranks.** At 1 MB, binary rises from 1.03 ms
at $p = 2$ to 4.96 ms at $p = 8$, and binomial from 0.91 ms to 5.02 ms. Each added rank costs a
similar amount, between 0.5 and 0.9 ms, for both trees. On independent links
the cost would instead follow the number of rounds, which grows like
$\log_2 p$. A near constant cost per added rank fits the explanation above,
since each added rank is one more full copy.

## 5. Reproduction

```
python3.12 -m venv ~/.venvs/cs422-proj5
~/.venvs/cs422-proj5/bin/pip install -r requirements.txt
~/.venvs/cs422-proj5/bin/python allgather.py   # correctness checks
~/.venvs/cs422-proj5/bin/python broadcast.py   # correctness checks
~/.venvs/cs422-proj5/bin/python bench.py       # about 75 s: results/ and plots/
```
