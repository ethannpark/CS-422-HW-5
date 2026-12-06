import torch
import torch.distributed as dist


def binary_tree_broadcast(tensor: torch.Tensor, root: int = 0) -> torch.Tensor:
    rank = dist.get_rank()
    size = dist.get_world_size()

    #check bounds
    if not 0 <= root < size:
        raise ValueError(f"root must be in [0, {size - 1}], got {root}")
    if not tensor.is_contiguous():
        raise ValueError("tensor must be contiguous")

    # shift in case root != 0, so the root is node 0 of the tree
    rel_rank = (rank - root) % size

    #binary tree part, in heap order: parent of i is (i - 1) // 2, children are 2i + 1 and 2i + 2
    if rel_rank > 0: #everyone except the root first waits for the full message from its parent
        src = ((rel_rank - 1) // 2 + root) % size
        dist.irecv(tensor, src=src).wait()

    #then forward it to the left child, then the right child (one send per step, as in lecture)
    for child_rel in (2 * rel_rank + 1, 2 * rel_rank + 2):
        if child_rel < size: #if child exists
            dst = (child_rel + root) % size
            dist.isend(tensor, dst=dst).wait()

    return tensor


def main() -> None:
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        size = dist.get_world_size()
        num_elems = 8
        expected = torch.arange(num_elems, dtype=torch.int32)

        #try every rank as the root
        for root in range(size):
            if rank == root:
                buf = expected.clone()
            else:
                buf = torch.full((num_elems,), -1, dtype=torch.int32)

            binary_tree_broadcast(buf, root=root)

            if not torch.equal(buf, expected):
                raise RuntimeError(f"Rank {rank} got {buf.tolist()} from root {root}, expected {expected.tolist()}")

        print(f"Rank {rank} received the correct data from all {size} roots", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
