import torch
import torch.distributed as dist


def recursive_doubling_allgather(local_chunk: torch.Tensor) -> list[torch.Tensor]:
    """Gather equal-shaped, equal-dtype CPU tensors in rank order.

    Every rank in the Gloo process group calls this with its own chunk.
    The textbook algorithm requires a power-of-two number of ranks.
    """
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Recursive doubling needs a power-of-two rank count.")

    # Row i holds the chunk that started on rank i. One contiguous buffer
    # lets us send or receive several neighboring rows in one message.
    gathered = local_chunk.new_empty((size, *local_chunk.shape))
    gathered[rank].copy_(local_chunk)

    # Each rank starts with one chunk. Each exchange doubles that count.
    block_size = 1
    while block_size < size:
        # XOR flips the rank bit for this round. With four ranks, rank 0
        # first swaps with rank 1, then swaps with rank 2.
        partner = rank ^ block_size

        # Round down to the first rank in each block. In round two, rank 0
        # sends rows 0 and 1 and receives rows 2 and 3 directly into place.
        send_start = (rank // block_size) * block_size
        receive_start = (partner // block_size) * block_size
        send_rows = gathered[send_start : send_start + block_size]
        receive_rows = gathered[receive_start : receive_start + block_size]

        # Post both operations before waiting. The next round needs all
        # the rows from this exchange, so wait before growing the block.
        receive = dist.irecv(receive_rows, src=partner)
        send = dist.isend(send_rows, dst=partner)
        receive.wait()
        send.wait()
        block_size *= 2

    # Split the full buffer into one tensor per rank, just like Ring AllGather.
    return list(gathered.unbind())


def main() -> None:
    # torchrun launches the processes. Gloo connects them over the network.
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        size = dist.get_world_size()
        local_chunk = torch.tensor([rank, rank + 100])
        result = torch.stack(recursive_doubling_allgather(local_chunk))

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
