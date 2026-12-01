"""Check that PyTorch sees the GPU and that it is actually faster than the CPU here.

Prints the PyTorch / CUDA versions and the device, then times
  1. a large matrix multiply (raw throughput), and
  2. training steps of an MLP the size used by the v0.9 learned dynamics model,
on the CPU and, if available, on CUDA. Run it on every new machine before training.

    .\\.venv\\Scripts\\python.exe tools\\check_gpu.py
"""

from __future__ import annotations

import platform
import sys
import time


def timed(fn, sync, repeats: int) -> float:
    fn()  # warm-up (CUDA context, kernels)
    sync()
    t = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync()
    return (time.perf_counter() - t) / repeats


def bench(torch, device: str) -> tuple[float, float]:
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    n = 2048
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    t_mm = timed(lambda: a @ b, sync, 10)
    gflops = 2 * n ** 3 / t_mm / 1e9

    net = torch.nn.Sequential(
        torch.nn.Linear(40, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(),
        torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, 33)).to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    x = torch.randn(4096, 40, device=device)
    y = torch.randn(4096, 33, device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(net(x), y).backward()
        opt.step()

    t_step = timed(step, sync, 20)
    return gflops, 4096 / t_step


def main() -> int:
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. See docs/GPU_RUNBOOK.md, step 3.")
        return 1
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}")
    print(f"PyTorch {torch.__version__}, built for CUDA {torch.version.cuda or 'none (CPU-only build)'}")
    cuda = torch.cuda.is_available()
    print(f"CUDA available: {cuda}")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
    elif torch.version.cuda is None:
        print("This is a CPU-only PyTorch build: reinstall with the CUDA index URL (runbook step 3).")

    rows = [("cpu", *bench(torch, "cpu"))]
    if cuda:
        rows.append(("cuda", *bench(torch, "cuda")))
    print("\ndevice   matmul 2048^2 (GFLOP/s)   MLP training (samples/s, batch 4096)")
    for dev, gf, sps in rows:
        print(f"{dev:6s}   {gf:22.0f}   {sps:12.0f}")
    if cuda:
        print(f"\nGPU speed-up: matmul {rows[1][1] / rows[0][1]:.1f}x, MLP training {rows[1][2] / rows[0][2]:.1f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
