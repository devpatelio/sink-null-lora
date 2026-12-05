"""Compare logical-rank expert LoRA with a zero-padded execution representation.

The default CPU check uses batched matmul to verify the algebra. --device cuda
benchmarks PyTorch's grouped_mm against a per-expert loop on the selected GPU.
Inputs are already grouped by expert. Setup, base MLP and optimizer are excluded.
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F


PROJECTIONS = {"fc1": (2048, 1536), "fc2": (768, 2048)}


def reference(x, a, b, sizes, scale):
    outputs = [
        F.linear(F.linear(chunk, a[i]) * scale, b[i])
        for i, chunk in enumerate(x.split(sizes))
    ]
    return torch.cat(outputs)


def padded(x, a, b, sizes, scale):
    # The optimizer owns only a and b. Autograd slices away the scratch lanes.
    if x.shape[0] == 0:
        return reference(x, a, b, sizes, scale)
    live_rank = a.shape[1]
    extra = (-live_rank) % 8
    if extra:
        a = F.pad(a, (0, 0, 0, extra))
        b = F.pad(b, (0, extra))
    if x.is_cuda:
        active = [i for i, size in enumerate(sizes) if size]
        if len(active) != len(sizes):
            indices = torch.tensor(active, device=x.device)
            a, b = a.index_select(0, indices), b.index_select(0, indices)
        counts = torch.tensor([sizes[i] for i in active], device=x.device, dtype=torch.int32)
        offsets = counts.cumsum(0, dtype=torch.int32)
        h = F.grouped_mm(x, a.transpose(1, 2), offs=offsets)
        return F.grouped_mm(h * scale, b.transpose(1, 2), offs=offsets)

    # CPU oracle only. Pad token counts here to express the two operations as bmm.
    chunks = x.split(sizes)
    max_size = max(sizes)
    stacked = torch.stack([
        F.pad(chunk, (0, 0, 0, max_size - n)) for chunk, n in zip(chunks, sizes)
    ])
    h = stacked.bmm(a.transpose(1, 2))
    y = (h * scale).bmm(b.transpose(1, 2))
    return torch.cat([rows[:n] for rows, n in zip(y, sizes)])


def forward_backward(op, factors, sizes, scale, upstream):
    y = op(*factors, sizes, scale)
    return (y.detach(), *torch.autograd.grad(y, factors, grad_outputs=upstream))


def time_cuda(call, iterations):
    for _ in range(5):
        call()
    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            call()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start) / iterations)
    return statistics.median(samples)


def run(args, projection):
    device = torch.device(args.device)
    dtype = torch.float64 if device.type == "cpu" else torch.bfloat16
    din, dout = PROJECTIONS[projection]
    sizes, rank = args.splits, args.rank
    torch.manual_seed(42)

    def random(shape):
        return torch.randn(shape, dtype=dtype, device=device)

    x = random((sum(sizes), din))
    a = random((len(sizes), rank, din)) / din**0.5
    b = random((len(sizes), dout, rank)) / rank**0.5
    factors = tuple(t.requires_grad_() for t in (x, a, b))
    upstream = random((sum(sizes), dout))

    def measure(op):
        return forward_backward(op, factors, sizes, 32 / rank, upstream)

    gold = measure(reference)
    result = measure(padded)
    physical_rank = rank + (-rank) % 8
    print(f"{projection} {device} rank={rank}, physical rank={physical_rank}, rows={sizes}")
    for name, ref, found in zip(("output", "dX", "dA", "dB"), gold, result):
        ref64, found64 = ref.double(), found.double()
        relative = ((ref64 - found64).norm() / ref64.norm().clamp_min(1e-12)).item()
        print(f"  {name} relative L2 difference {relative:.3g}")
        if not relative <= (1e-10 if device.type == "cpu" else 0.03):
            raise RuntimeError(f"{name} exceeded the reference tolerance")
    if device.type == "cuda":
        for op in (reference, padded):
            ms = time_cuda(lambda: measure(op), args.iterations)
            print(f"  {op.__name__} forward + backward, median {ms:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--splits", default="7,0,1,15",
                        help="Comma-separated counts of routed rows on one device.")
    parser.add_argument("--projection", choices=["fc1", "fc2", "both"], default="both")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    try:
        args.splits = [int(n) for n in args.splits.split(",")]
    except ValueError:
        parser.error("Use comma-separated integer row counts.")
    if min(args.splits) < 0 or min(args.rank, args.iterations) < 1:
        parser.error("Use nonnegative row counts and positive rank/iterations.")
    if args.device == "cuda" and (not torch.cuda.is_available() or not hasattr(F, "grouped_mm")):
        parser.error("CUDA timing requires a GPU and torch.nn.functional.grouped_mm, as in the training venv.")
    for projection in (PROJECTIONS if args.projection == "both" else [args.projection]):
        run(args, projection)
