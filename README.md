# CS 422 Project 5: Collective Communication

AllGather and Broadcast built from point-to-point operations only
(`isend`, `irecv`, `wait`) on the PyTorch `torch.distributed` gloo backend.
All ranks run as processes on one machine over the loopback interface.

| Collective | Algorithm          | Rank count   |
|------------|--------------------|--------------|
| AllGather  | Ring               | any          |
| AllGather  | Recursive doubling | power of two |
| AllGather  | Swing              | power of two |
| Broadcast  | Binary tree        | any          |
| Broadcast  | Binomial tree      | any          |

Results and analysis are in [`report.pdf`](report.pdf).

## Setup

Requires macOS or Linux and a Python version that has PyTorch wheels (3.12 was
used here).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Correctness checks

```sh
python allgather.py   # about 30 s
python broadcast.py   # about 15 s
```

Each prints one `PASS` line per rank count.

## Benchmarks

```sh
python bench.py              # full run, then plot (about 70 s on 10 cores, 16 GB)
python bench.py --quick      # smoke run
python bench.py --plot-only  # replot from results/results.csv
```

Both the full and `--quick` runs overwrite `results/` and `plots/`, including
the committed data behind the report.

The harness picks rank counts and message size limits based on the machine's
cores and RAM. To override them, use `--max-ranks`, `--size-ranks`,
`--max-size`, and `--fixed-size` (sizes in bytes; see `python bench.py --help`).

## Layout

| Path               | Contents                                                |
|--------------------|---------------------------------------------------------|
| `allgather.py`     | AllGather algorithms and their self-check               |
| `broadcast.py`     | Broadcast algorithms and their self-check               |
| `bench.py`         | Shared benchmark harness and plotting                   |
| `results/`         | `results.csv` (timings) and `meta.json` (machine, settings) |
| `plots/`           | Completion time vs message size and vs rank count       |
| `report.md`        | Report source                                           |

To rebuild the report (needs pandoc and XeLaTeX):

```sh
pandoc report.md -o report.pdf --pdf-engine=xelatex
```
