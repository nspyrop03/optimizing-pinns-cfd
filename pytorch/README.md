# PyTorch Implementation & Optimizations

This directory contains the PyTorch codebase for solving the 2D cylinder flow problem using Physics-Informed Neural Networks (PINNs). 

Based on the profiling of the baseline implementation, the primary bottlenecks identified were **dispatch overhead** and **inefficient memory access**, leading to low hardware utilization. To address this, a fully refactored codebase was developed to minimize CPU-GPU communication and streamline Automatic Differentiation (AD) computations.

## Three Progressive Optimization Strategies

Our PyTorch implementations are divided into three progressively optimized experiments. 

### 1. Eager Mode Algorithmic Optimizations (`pytorch-optimized`)
Before applying advanced compiler techniques, the baseline code was heavily refactored using pure PyTorch logic. This experiment serves as the new baseline and includes:
* **Pure PyTorch Tensors:** Complete removal of NumPy dependencies. All collocation points and coefficients are generated and strictly kept in VRAM, eliminating costly CPU-GPU data transfers.
* **Input Concatenation:** Instead of feeding separate $x$ and $y$ coordinate vectors, training points are concatenated into a single $[N, 2]$ tensor. This reduces `torch.autograd.grad` calls, allowing the algorithm to compute gradients with respect to both spatial dimensions in a single backward pass.
* **Mega-batching Boundary Conditions:** Instead of multiple small forward passes for each boundary (inlet, outlet, walls, obstacle), all boundary points are concatenated into one large tensor. This single, massive forward pass maximizes Streaming Multiprocessor (SM) utilization and reduces the number of kernels dispatched by the CPU.

### 2. Hybrid Compilation (`pytorch-compile`)
This experiment attempts to accelerate the optimized codebase using `torch.compile`. 
* **The Challenge:** Fully compiling the training loop or the model fails due to a known `AOTAutograd` limitation: it does not currently support the "double backward" operations required to compute second-order derivatives in PINNs.
* **The Hybrid Solution:** The code is split into two parts. The continuous graph creation and spatial derivative calculations remain in **eager mode**. However, the residual calculations and MSE loss summations are grouped into an independent function that is compiled with aggressive optimizations. While this compiles the algebraic operations into an efficient kernel, the overall SM utilization drops slightly because the CPU remains the bottleneck during the uncompiled AD passes.

### 3. CUDA Graphs with RAR-D Handling (`pytorch-graphs`)
To definitively solve the CPU dispatch overhead, this experiment utilizes **CUDA Graphs** to capture and replay the entire sequence of operations (including the double backward pass).
* **The Challenge:** CUDA Graphs require strictly static tensor shapes and fixed memory pointers. However, the Residual-Based Adaptive Refinement (RAR-D) algorithm dynamically adds new collocation points during training, changing tensor shapes.
* **The Memory Management Solution:** 
  1. **Memory Pre-allocation:** Static buffers of the maximum possible size are pre-allocated in VRAM, filled initially with the starting points and padded with zeros.
  2. **Binary Masks:** Mask tensors $\{0,1\}$ are used during the loss computation so that padded "empty" spots do not contribute to the gradients.
  3. **In-place Injection:** When RAR-D samples new points (in eager mode), they are directly copied into the first available empty slots of the static tensors, updating the masks without breaking the memory pointers tracked by the CUDA Graph.

---

## Performance Highlights

By implementing the `pytorch-graphs` strategy, we successfully bypassed a big part of the overhead of PyTorch's standard eager execution. A direct comparison against the `baseline` implementation (from the `original_train.py` experiment) reveals substantial improvements across all computational metrics:

* **Drastic Memory Optimization:** A reduction in Peak VRAM consumption from **6.03 GB** (baseline) to **2.62 GB**. This was achieved by replacing dynamic tensor allocations with a static memory pool.
* **Accelerated Training:** Total training time was significantly reduced from **44.38 minutes** down to **27.97 minutes**, making it the fastest PyTorch configuration tested.
* **Enhanced Hardware Efficiency:** GPU Streaming Multiprocessor (SM) utilization saw a massive recovery. It increased from 38.57% to **57.16%** during the Adam optimization phase, and nearly doubled from 37.20% to **70.61%** during the L-BFGS phase by resolving previous CPU-bound bottlenecks.
* **Preserved Fidelity:** All computational gains were achieved without compromising physical accuracy. The relative $L_2$ errors for velocity magnitude (**1.02%**) and pressure (**1.66%**) slightly outperformed the baseline (1.05% and 1.68%, respectively).

---

## Directory Structure

* **`original_train.py`**: The baseline PyTorch training script. This codebase is adapted from the [Application-of-Physics-Informed-Neural-Networks-PINNs-in-Transport-Phenomena](https://github.com/giorgozzzz/Application-of-Physics-Informed-Neural-Networks-PINNs-in-Transport-Phenomena/) repository. It has been specifically augmented with NVTX (NVIDIA Tools Extension) annotations to enable precise tracing and performance profiling (e.g., via NVIDIA Nsight Systems) of the original workflow.
* **`torch_train.py`**: The main PyTorch training script developed for this thesis. It contains the fully refactored and accelerated PyTorch implementations, housing the logic and execution flows for all three optimization strategies (`pytorch-optimized`, `pytorch-compile`, and `pytorch-graphs`).

---

## Usage

To run the optimized PyTorch training script using CUDA Graphs:

```bash
python3 torch_train.py --name "experiment_name" --mode graph --epochs 35000 --iters 1000
```