"""Benchmark local Gloo AllGather and Broadcast implementations and plot their results."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


ALGORITHM_NAMES = ("Ring", "Recursive Doubling", "Swing")
BROADCAST_NAMES = ("Binomial Tree", "Binary Tree")


def run_worker(args):
    # torchrun starts one worker per rank. Each worker runs both algorithms
    # with its own chunk and checks the full result it receives.
    import torch
    import torch.distributed as dist

    from recursive_doubling_allgather import recursive_doubling_allgather
    from ring_allgather import ring_allgather
    from swing_allgather import swing_allgather
    from binomial_tree_broadcast import binomial_tree_broadcast
    from binary_tree_broadcast import binary_tree_broadcast

    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        results = {}
        for size_kib in sorted(set(args.sizes_kib)):
            num_elems = size_kib * 1024 // 4
            # Each int32 takes four bytes. Use the source rank as the test data.
            local_chunk = torch.full((size_kib * 1024 // 4,), rank, dtype=torch.int32)
            results[size_kib] = {}
            ############# all gather #########
            for name, allgather in zip(
                ALGORITHM_NAMES, (ring_allgather, recursive_doubling_allgather, swing_allgather)
            ):
                # Warm up and check every rank's result before taking measurements.
                chunks = allgather(local_chunk)
                if len(chunks) != world_size or any(
                    not torch.all(chunk == source_rank).item()
                    for source_rank, chunk in enumerate(chunks)
                ):
                    raise RuntimeError(f"{name} returned incorrect data on rank {rank}")
                del chunks

                samples_ms = []
                elapsed = torch.empty((), dtype=torch.float64)
                for _ in range(args.repeats):
                    # Line up the ranks before starting the clock. The rank that
                    # takes longest determines the completion time for this trial.
                    dist.barrier()
                    start = perf_counter()
                    chunks = allgather(local_chunk)
                    duration = perf_counter() - start
                    del chunks
                    # Share the maximum elapsed time with all ranks. This
                    # exchange happens after the clock stops.
                    elapsed.fill_(duration)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    samples_ms.append(elapsed.item() * 1000)
                results[size_kib][name] = median(samples_ms)
            ########### broadcast ##########
            for name, broadcast in zip(
                BROADCAST_NAMES, (binomial_tree_broadcast, binary_tree_broadcast)
            ):
                # Warm up and verify every rank receives rank 0's payload.
                bcast_buf = torch.full(
                    (num_elems,), 42 if rank == 0 else -1, dtype=torch.int32
                )
                broadcast(bcast_buf, root=0)
                if not torch.all(bcast_buf == 42).item():
                    raise RuntimeError(f"{name} returned incorrect data on rank {rank}")

                samples_ms = []
                elapsed = torch.empty((), dtype=torch.float64)
                for _ in range(args.repeats):
                    dist.barrier()
                    start = perf_counter()
                    broadcast(bcast_buf, root=0)
                    duration = perf_counter() - start
                    elapsed.fill_(duration)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    samples_ms.append(elapsed.item() * 1000)
                del bcast_buf
                results[size_kib][name] = median(samples_ms)
        # Only rank 0 sends the timing table back to the launcher on stdout.
        if rank == 0:
            print(json.dumps(results), flush=True)
    finally:
        dist.destroy_process_group()


def run_rank_count(rank_count, sizes_kib, args):
    print(f"Benchmarking {rank_count} ranks at {sizes_kib} KiB per rank", flush=True)
    # Launch a fresh process group for each rank count. Use loopback by
    # default for these single-machine tests (lo0 on macOS, lo on Linux).
    worker_env = os.environ.copy()
    worker_env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--master-addr=127.0.0.1", f"--master-port={args.port}",
        f"--nproc-per-node={rank_count}", str(Path(__file__).resolve()),
        "--worker", "--repeats", str(args.repeats),
        "--sizes-kib", *map(str, sizes_kib),
    ]
    completed = subprocess.run(
        command, env=worker_env, stdout=subprocess.PIPE, text=True, check=True
    )
    return json.loads(completed.stdout)


def save_plot(plt, x_values, measurements, xlabel, title, path, names=ALGORITHM_NAMES, log_x=False):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    # Each measurement row is one x-axis setting and contains both timings.
    for name in names:
        ax.plot(x_values, [row[name] for row in measurements], marker="o", label=name)
    if log_x:
        ax.set_xscale("log", base=2)
    ax.set_xticks(x_values, labels=[f"{value:,}" for value in x_values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Median completion time (ms)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 8],
                        help="Power-of-two rank counts for the rank sweep.")
    parser.add_argument("--sizes-kib", nargs="+", type=int,
                        default=[1, 4, 16, 64, 256, 1024, 4096, 8192],
                        help="Per-rank chunk sizes for the message-size sweep.")
    parser.add_argument("--fixed-ranks", type=int, default=4,
                        help="Rank count for the message-size sweep.")
    parser.add_argument("--fixed-size-kib", type=int, default=256,
                        help="Per-rank chunk size for the rank sweep.")
    parser.add_argument("--repeats", type=int, default=7,
                        help="Timed trials for each algorithm and setting.")
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    parser.add_argument("--port", type=int, default=29625)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    rank_counts = sorted(set(args.ranks))
    sizes_kib = sorted(set(args.sizes_kib))
    if any(count < 1 or count & (count - 1) for count in [*rank_counts, args.fixed_ranks]):
        parser.error("Rank counts must be positive powers of two for Recursive Doubling and Swing.")
    if min(*sizes_kib, args.fixed_size_kib, args.repeats) < 1:
        parser.error("Message sizes and repeat count must be positive.")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")

    if args.worker:
        run_worker(args)
        return
    if "LOCAL_RANK" in os.environ:
        parser.error("Run main.py with Python directly. It launches torchrun for each rank count.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    for rank_count in sorted(set(rank_counts) | {args.fixed_ranks}):
        # Combine the sizes needed for both plots. If the two sweeps share
        # a rank-count and message-size pair, measure that pair only once.
        requested_sizes = set()
        if rank_count == args.fixed_ranks:
            requested_sizes.update(sizes_kib)
        if rank_count in rank_counts:
            requested_sizes.add(args.fixed_size_kib)
        results[rank_count] = run_rank_count(rank_count, sorted(requested_sizes), args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    size_path = args.output_dir / "allgather_vs_message_size.png"
    rank_path = args.output_dir / "allgather_vs_rank_count.png"
    # Read across message sizes at one rank count for the first plot.
    # Read across rank counts at one message size for the second plot.
    save_plot(
        plt, sizes_kib, [results[args.fixed_ranks][str(size)] for size in sizes_kib],
        "Message size per rank (KiB)", f"AllGather at {args.fixed_ranks} ranks",
        size_path, log_x=True,
    )
    save_plot(
        plt, rank_counts, [results[count][str(args.fixed_size_kib)] for count in rank_counts],
        "Number of ranks", f"AllGather at {args.fixed_size_kib:,} KiB per rank",
        rank_path,
    )
    #print(f"Saved {size_path} and {rank_path}")


    ####Broadcast
    bcast_size_path = args.output_dir / "broadcast_vs_message_size.png"
    bcast_rank_path = args.output_dir / "broadcast_vs_rank_count.png"
    save_plot(
        plt, sizes_kib, [results[args.fixed_ranks][str(size)] for size in sizes_kib],
        "Message size (KiB)", f"Broadcast at {args.fixed_ranks} ranks",
        bcast_size_path, names=BROADCAST_NAMES, log_x=True,
    )
    save_plot(
        plt, rank_counts, [results[count][str(args.fixed_size_kib)] for count in rank_counts],
        "Number of ranks", f"Broadcast at {args.fixed_size_kib:,} KiB",
        bcast_rank_path, names=BROADCAST_NAMES,
    )
    print(f"Saved {size_path}, {rank_path}, {bcast_size_path}, and {bcast_rank_path}")

if __name__ == "__main__":
    main()
