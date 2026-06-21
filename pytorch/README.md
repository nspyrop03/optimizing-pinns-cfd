# PyTorch Implementation & Optimizations for PINNs

This directory contains the PyTorch codebase for solving the 2D cylinder flow problem using Physics-Informed Neural Networks (PINNs). 

Based on initial profiling, the primary bottlenecks in standard PyTorch PINN training are **CPU dispatch overhead** and **inefficient memory access**, leading to severe GPU underutilization. This directory houses a fully refactored codebase designed to minimize CPU-GPU communication, streamline Automatic Differentiation (AD), and fully saturate the GPU.

---

## 📂 Directory Structure

* **`torch_train.py`**: The core, highly optimized training script developed for this thesis. It houses the logic for all three optimization strategies (`default`, `compile`, and `graph`) controllable via CLI flags.
* **`original_train.py`**: The baseline PyTorch script. Adapted from the [Application of PINNs in Transport Phenomena](https://github.com/giorgozzzz/Application-of-Physics-Informed-Neural-Networks-PINNs-in-Transport-Phenomena/) repo, augmented specifically with **NVTX (NVIDIA Tools Extension)** annotations to enable precise performance profiling (e.g., via Nsight Systems) of the original unoptimized workflow.

---

## 💻 Quick Start & Usage

The main script (`torch_train.py`) allows you to seamlessly switch between the three optimization strategies using the `--mode` flag.

**1. Run with CUDA Graphs (Maximum Performance - Recommended)**
```bash
python3 torch_train.py --name "exp_graph" --mode graph --epochs 35000 --iters 1000
```

**2. Run with Pure Eager Optimizations (The New Baseline)**
```bash
python3 torch_train.py --name "exp_eager" --mode default --epochs 35000 --iters 1000
```

**3. Run with Hybrid Compilation (`torch.compile`)**
```bash
python3 torch_train.py --name "exp_compile" --mode compile --epochs 35000 --iters 1000
```

---

## ⚡ Performance Highlights

By implementing the `pytorch-graphs` strategy, we successfully bypassed the overhead of PyTorch's standard eager execution. A direct comparison against the original baseline (`original_train.py`) reveals substantial improvements:

* 📉 **Drastic Memory Optimization:** Peak VRAM dropped from **6.03 GB** to **2.62 GB** by replacing dynamic tensor allocations with a zero-fragmentation static memory pool.
* ⏱️ **Accelerated Training:** Total training time was reduced from **44.38 minutes** to **27.97 minutes** (fastest PyTorch configuration).
* 🚀 **Enhanced Hardware Efficiency:** GPU SM utilization recovered from 38.57% to **57.16%** (Adam phase), and nearly doubled from 37.20% to **70.61%** (L-BFGS phase).
* 🎯 **Preserved Fidelity:** Achieved without compromising physical accuracy. Relative $L_2$ errors for velocity magnitude (**1.02%**) and pressure (**1.66%**) slightly outperformed the baseline.

---

## 🔬 Deep Dive: Three Progressive Optimization Strategies

To achieve the results above, the codebase was progressively refactored. 

### 1. Eager Mode Algorithmic Optimizations (`--mode default`)
Before applying compiler techniques, the baseline was heavily refactored using pure PyTorch logic:
* **No NumPy:** All collocation points/coefficients are generated and kept strictly in VRAM, eliminating CPU-GPU data transfer bottlenecks.
* **Spatial Concatenation:** Spatial coordinates ($x, y$) are concatenated into a single $[N, 2]$ tensor. This cuts `torch.autograd.grad` calls in half, computing gradients for both dimensions in a single backward pass.
* **Mega-batching Boundaries:** Instead of multiple small forward passes (inlet, outlet, walls, obstacle), all boundary points are concatenated into one massive tensor. This maximizes SM utilization and reduces CPU kernel dispatching.

### 2. Hybrid Compilation (`--mode compile`)
Attempts to accelerate the optimized codebase using `torch.compile`. 
> **The Challenge:** Fully compiling PINN training fails because `AOTAutograd` currently does not support the "double backward" operations required for second-order PDE derivatives.
* **The Solution:** A hybrid approach. Graph creation and spatial derivatives remain in eager mode, while residual calculations and MSE loss summations are isolated and compiled. *Result: Minor speedups, but the CPU remains a bottleneck during the uncompiled AD passes.*

### 3. CUDA Graphs with Dynamic RAR-D (`--mode graph`)
To definitively solve CPU dispatch overhead, we capture and replay the entire operation sequence (including the double backward pass) using CUDA Graphs.
> **The Challenge:** CUDA Graphs require strictly static tensor shapes. However, the Residual-Based Adaptive Refinement (RAR-D) algorithm dynamically adds new collocation points during training, changing tensor shapes.
* **The Memory Management Solution:** 1. **Pre-allocation:** Static buffers of the maximum possible size are pre-allocated in VRAM and padded with zeros.
  2. **Binary Masks:** Mask tensors $\{0,1\}$ are introduced into the loss computation to ensure padded "empty" spots do not contribute to gradients.
  3. **In-place Injection:** When RAR-D samples new points via eager mode, they are copied directly into the first available empty slots of the static tensors. This updates the masks without breaking the static memory pointers tracked by the CUDA Graph.