import torch
import torch.distributed as dist


def binomial_tree_broadcast(tensor: torch.Tensor, root: int = 0) -> torch.Tensor:
    rank = dist.get_rank()
    size = dist.get_world_size()

    #check bounds
    if not 0 <= root < size:
        raise ValueError(f"root must be in [0, {size - 1}], got {root}")
    if not tensor.is_contiguous():
        raise ValueError("tensor must be contiguous")

    # shift in case root != 0
    rel_rank = (rank - root) % size

    #binomial tree part:
    mask = 1
    while mask < size: #If still need to send more
        if rel_rank < mask: #if within the mask that already recieved data
            dst_rel = rel_rank + mask
            if dst_rel < size: #if place to send exists
                dst = (dst_rel + root) % size
                req = dist.isend(tensor, dst=dst)
                req.wait()
        elif rel_rank < 2 * mask: #if outside the mask that already recieved data (so it still needs to)
            src_rel = rel_rank - mask
            src = (src_rel + root) % size
            req = dist.irecv(tensor, src=src)
            req.wait()
        mask *= 2

    return tensor


def main() -> None:
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        root = 0
        num_elems = 8

        if rank == root:
            buf = torch.arange(num_elems, dtype=torch.int32)
        else:
            buf = torch.full((num_elems,), -1, dtype=torch.int32)

        binomial_tree_broadcast(buf, root=root)

        expected = torch.arange(num_elems, dtype=torch.int32)
        if not torch.equal(buf, expected):
            raise RuntimeError(f"Rank {rank} got {buf.tolist()}, expected {expected.tolist()}")

        print(f"Rank {rank} received {buf.tolist()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
