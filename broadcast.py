"""Broadcast via point-to-point gloo isend/irecv: Binary tree, Binomial tree.

Each function takes a 1-D tensor (same length on every rank; only root's holds
real data), fills it in place with root's data on every rank, and returns it.

Run `python broadcast.py` for the correctness self-check.
"""
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from allgather import LOOPBACK, free_port


def _tree_bcast(t, root, parent, children):
    """parent/children are relative ranks (0 = root); parent None at the root."""
    p = dist.get_world_size()
    if parent is not None:
        dist.irecv(t, (parent + root) % p).wait()
    for c in children:
        dist.isend(t, (c + root) % p).wait()
    return t


def broadcast_binary_tree(t, root=0):
    p = dist.get_world_size()
    v = (dist.get_rank() - root) % p
    parent = (v - 1) // 2 if v else None
    children = [c for c in (2 * v + 1, 2 * v + 2) if c < p]
    return _tree_bcast(t, root, parent, children)


def broadcast_binomial_tree(t, root=0):
    p = dist.get_world_size()
    v = (dist.get_rank() - root) % p
    low = v & -v if v else 1 << (p - 1).bit_length()  # lowest set bit, or 2^ceil(log2 p) at root
    parent = v - low if v else None
    mask, children = low >> 1, []
    while mask:  # largest subtree first
        if v + mask < p:
            children.append(v + mask)
        mask >>= 1
    return _tree_bcast(t, root, parent, children)


ALGOS = {
    "binary_tree": broadcast_binary_tree,
    "binomial_tree": broadcast_binomial_tree,
}


def _check_worker(rank, p, port, sizes):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=p)
    try:
        for name, fn in ALGOS.items():
            for root in sorted({0, p - 1}):
                for n in sizes:
                    want = torch.arange(n, dtype=torch.int64)
                    t = want.clone() if rank == root else torch.zeros(n, dtype=torch.int64)
                    out = fn(t, root)
                    assert torch.equal(out, want), f"{name} p={p} root={root} n={n} rank={rank}"
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", LOOPBACK)
    sizes = [1, 7, 1024, 1 << 20]
    for p in (2, 3, 4, 5, 6, 7, 8, 16):
        mp.spawn(_check_worker, args=(p, free_port(), sizes), nprocs=p)
        print(f"PASS p={p:2d} {', '.join(ALGOS)}")
