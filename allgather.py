"""AllGather via point-to-point gloo isend/irecv: Ring, Recursive doubling, Swing.

Each function takes this rank's 1-D chunk (same length n on every rank) and
returns a 1-D tensor of length p*n where block r is rank r's chunk.

Run `python allgather.py` for the correctness self-check.
"""
import functools
import os
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def exchange(send_t, send_to, recv_t, recv_from):
    reqs = [dist.isend(send_t, send_to), dist.irecv(recv_t, recv_from)]
    for r in reqs:
        r.wait()


def _setup(chunk):
    p, rank, n = dist.get_world_size(), dist.get_rank(), chunk.numel()
    out = chunk.new_empty(p * n)
    out[rank * n:(rank + 1) * n] = chunk
    return out, p, rank, n


def _require_pow2(p):
    if p & (p - 1):
        raise ValueError(f"world size {p} is not a power of two")


def allgather_ring(chunk):
    out, p, rank, n = _setup(chunk)
    blk = lambda i: out[i * n:(i + 1) * n]
    right, left = (rank + 1) % p, (rank - 1) % p
    for s in range(p - 1):
        exchange(blk((rank - s) % p), right, blk((rank - s - 1) % p), left)
    return out


def allgather_recursive_doubling(chunk):
    out, p, rank, n = _setup(chunk)
    _require_pow2(p)
    d = 1
    while d < p:
        partner = rank ^ d
        mine, theirs = (rank // d) * d, (partner // d) * d
        exchange(out[mine * n:(mine + d) * n], partner,
                 out[theirs * n:(theirs + d) * n], partner)
        d *= 2
    return out


def swing_peer(r, s, p):
    k = p.bit_length() - 2 - s  # AllGather visits peers farthest first (reverse of reduce-scatter)
    rho = (1 - (-2) ** (k + 1)) // 3  # k = 0, 1, 2, ...: 1, -1, 3, -5, 11, ...
    return (r + rho) % p if r % 2 == 0 else (r - rho) % p


@functools.lru_cache
def swing_schedule(p):
    """have[s][r] = sorted block indices rank r holds before step s."""
    _require_pow2(p)
    have = [[[r] for r in range(p)]]
    for s in range(p.bit_length() - 1):
        cur = have[-1]
        nxt = []
        for r in range(p):
            a, b = set(cur[r]), set(cur[swing_peer(r, s, p)])
            assert not a & b, f"swing overlap p={p} s={s} r={r}"
            nxt.append(sorted(a | b))
        have.append(nxt)
    assert all(len(h) == p for h in have[-1]), f"swing incomplete p={p}"
    return have


def allgather_swing(chunk):
    out, p, rank, n = _setup(chunk)
    have = swing_schedule(p)
    blk = lambda i: out[i * n:(i + 1) * n]
    for s in range(len(have) - 1):
        peer = swing_peer(rank, s, p)
        send = torch.cat([blk(i) for i in have[s][rank]])
        recv = out.new_empty(len(have[s][peer]) * n)
        exchange(send, peer, recv, peer)
        for j, i in enumerate(have[s][peer]):
            blk(i).copy_(recv[j * n:(j + 1) * n])
    return out


ALGOS = {
    "ring": allgather_ring,
    "recursive_doubling": allgather_recursive_doubling,
    "swing": allgather_swing,
}


LOOPBACK = "lo0" if sys.platform == "darwin" else "lo"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _check_worker(rank, p, port, algos, sizes):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=p)
    try:
        for name in algos:
            for n in sizes:
                chunk = torch.arange(rank * n, (rank + 1) * n, dtype=torch.int64)
                out = ALGOS[name](chunk)
                assert torch.equal(out, torch.arange(p * n)), f"{name} p={p} n={n} rank={rank}"
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", LOOPBACK)
    sizes = [1, 7, 1024, 1 << 20]
    cases = [(p, list(ALGOS)) for p in (2, 4, 8, 16)] + [(p, ["ring"]) for p in (3, 5, 6)]
    for p, algos in cases:
        mp.spawn(_check_worker, args=(p, free_port(), algos, sizes), nprocs=p)
        print(f"PASS p={p:2d} {', '.join(algos)}")
