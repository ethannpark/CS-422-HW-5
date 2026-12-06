import torch
import torch.distributed as dist


def ring_allgather(local_chunk: torch.Tensor) -> list[torch.Tensor]:
    """Gather equal-shaped, equal-dtype CPU tensors in rank order.

    Every rank in the initialized Gloo process group must call this function
    with its own chunk.
    """
    # Each process runs this function. Its rank is its ID in the group,
    # and size is the total number of processes.
    rank = dist.get_rank()
    size = dist.get_world_size()

    # Treat the ranks as a circle. The modulo (%) wraps around so that,
    # with four ranks, rank 3 sends to rank 0 and rank 0 receives from rank 3.
    next_rank = (rank + 1) % size
    previous_rank = (rank - 1) % size

    # chunks[i] is the data that originally belonged to rank i.
    # Every process has its own list. Start by filling only our own slot.
    chunks = [torch.empty_like(local_chunk, memory_format=torch.contiguous_format)
              for _ in range(size)]
    chunks[rank].copy_(local_chunk)

    # We already have one chunk and receive one new chunk per round.
    for step in range(size - 1):
        # The slot numbers track who originally owned each chunk.
        # With four ranks, rank 0 first sends chunk 0 and receives chunk 3.
        # In the next round, it forwards chunk 3 and receives chunk 2.
        send_index = (rank - step) % size
        receive_index = (rank - step - 1) % size

        # Post the receive and start the send before waiting on either.
        # By the next round, the received chunk is ready to forward.
        receive = dist.irecv(chunks[receive_index], src=previous_rank)
        send = dist.isend(chunks[send_index], dst=next_rank)
        receive.wait()
        send.wait()

    # Every slot is filled, so the list is already in original rank order.
    return chunks


def main() -> None:
    # Connect the processes that torchrun launched using the Gloo backend.
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        size = dist.get_world_size()
        # Give each process a distinct pair of numbers so we can check
        # where each chunk came from.
        local_chunk = torch.tensor([rank, rank + 100])
        chunks = ring_allgather(local_chunk)

        # Stack the chunks into rows and compare with the expected rank order.
        result = torch.stack(chunks)
        ranks = torch.arange(size)
        expected = torch.stack((ranks, ranks + 100), dim=1)
        if not torch.equal(result, expected):
            raise RuntimeError(f"Rank {rank} got {result.tolist()}, expected {expected.tolist()}")

        print(f"Rank {rank} gathered {result.tolist()}\n", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
