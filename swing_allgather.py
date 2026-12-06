import torch
import torch.distributed as dist


def swing_peer(rank: int, step: int, size: int) -> int:
    """Swing peer pi(r, s): r + rho(s) for even r, r - rho(s) for odd r (mod size).

    rho(s) = sum_{i=0}^{s} (-2)^i = 1, -1, 3, -5, 11, ... = (1 - (-2)^(s+1)) / 3.
    """
    rho = (1 - (-2) ** (step + 1)) // 3
    return (rank + rho) % size if rank % 2 == 0 else (rank - rho) % size


def swing_allgather(local_chunk: torch.Tensor) -> list[torch.Tensor]:
    """Gather equal-shaped, equal-dtype CPU tensors in rank order.

    Every rank in the Gloo process group calls this with its own chunk.
    Swing requires a power-of-two number of ranks.
    """
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Swing needs a power-of-two rank count.")
    steps = size.bit_length() - 1  # log2(size)

    # Row i holds the chunk that started on rank i.
    gathered = local_chunk.new_empty((size, *local_chunk.shape))
    gathered[rank].copy_(local_chunk)

    # held[x] lists the rows rank x has so far. Every rank tracks all ranks the
    # same way, so sender and receiver agree on which rows (and in what order)
    # each message carries without exchanging any indices.
    held = [[x] for x in range(size)]

    # AllGather runs the reduce-scatter peers in reverse: pi(r, log n - 1 - s).
    # With eight ranks the ring distances are 3, 1, 1, and the data doubles each step.
    for step in range(steps):
        swing_step = steps - 1 - step
        partner = swing_peer(rank, swing_step, size)

        # The rows are not contiguous (rank 0 holds rows 0 and 3 after step 0),
        # so pack them into one buffer to send and unpack the received buffer.
        send_rows = gathered[held[rank]]
        receive_rows = gathered.new_empty((len(held[partner]), *local_chunk.shape))

        # Post both operations before waiting, as in the other algorithms.
        receive = dist.irecv(receive_rows, src=partner)
        send = dist.isend(send_rows, dst=partner)
        receive.wait()
        send.wait()
        gathered[held[partner]] = receive_rows

        # Each rank now also has everything its partner had.
        held = [held[x] + held[swing_peer(x, swing_step, size)] for x in range(size)]

    # Split the full buffer into one tensor per rank, like the other AllGathers.
    return list(gathered.unbind())


def main() -> None:
    # torchrun launches the processes. Gloo connects them over the network.
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        size = dist.get_world_size()
        local_chunk = torch.tensor([rank, rank + 100])
        result = torch.stack(swing_allgather(local_chunk))

        # Check every row against the pair originally held by that rank.
        ranks = torch.arange(size)
        expected = torch.stack((ranks, ranks + 100), dim=1)
        if not torch.equal(result, expected):
            raise RuntimeError(f"Rank {rank} got {result.tolist()}, expected {expected.tolist()}")

        print(f"Rank {rank} gathered {result.tolist()}\n", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
