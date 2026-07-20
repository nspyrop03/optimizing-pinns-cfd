# Parallelization and Optimization of Physics-Informed Neural Networks for Computational Fluid Mechanics Problems

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![JAX](https://img.shields.io/badge/JAX-Latest-orange)
![Flax](https://img.shields.io/badge/Flax-Latest-7A3E9D)
![CUDA](https://img.shields.io/badge/CUDA-12%2B-76B900?logo=nvidia&logoColor=white)

**Diploma Thesis** | School of Electrical and Computer Engineering, NTUA | Nikolas Spyropoulos, July 2026

**Supervisors**: G. Goumas (School of Electrical and Computer Engineering, NTUA) and M. Kavousanakis (School of Chemical Engineering, NTUA)

This repository contains the complete research, implementation, and benchmarking suite from my diploma thesis focused on **accelerating the training of Physics-Informed Neural Networks (PINNs)** for Computational Fluid Mechanics. 

By addressing fundamental hardware bottlenecks, implementing different mathematical architectures, and utilizing domain decomposition, this work achieves a **>70% reduction in training time** and a **>65% reduction in GPU memory consumption** compared to this standard [baseline](https://github.com/giorgozzzz/Application-of-Physics-Informed-Neural-Networks-PINNs-in-Transport-Phenomena/).

## 📑 Table of Contents
1. [Key Results & Performance](#-key-results--performance)
2. [Architectures & Methods](#-architectures--methods)
3. [Repository Structure](#-repository-structure)
4. [Quick Start](#-quick-start)
5. [Key Technical Insights](#-key-technical-insights)
6. [More information](#-more-information)

---

## 🚀 Key Results & Performance

The thesis investigates the 2D cylinder flow problem using two complementary ecosystems: **PyTorch** and **JAX**. 

*Methodology Note: All benchmarking comparisons (Time, Memory, Accuracy) utilize the exact same hyperparameter set (`H0`) across the baseline, PyTorch variants, and JAX implementation to ensure strict parity.*

### 1. JAX Implementation (Monolithic AOT Compilation)
By utilizing XLA compilation to eliminate Python interpreter overhead entirely:
* **Training Time:** 44.38 min $\rightarrow$ **13.23 min** *(70.2% faster)*
* **Peak VRAM:** 6.03 GB $\rightarrow$ **2.07 GB** *(65.7% reduction)*
* **Hardware Efficiency:** Reached **87.1%** SM utilization (Adam) and **80.8%** (L-BFGS).
* **Fidelity:** Maintained pristine relative $L_2$ errors of **1.02%** (velocity) and **1.66%** (pressure).

### 2. PyTorch Implementation (CUDA Graphs)
By introducing static memory pools to bypass dynamic allocation overheads:
* **Training Time:** 44.38 min $\rightarrow$ **27.97 min** *(37% faster)*
* **Peak VRAM:** 6.03 GB $\rightarrow$ **2.62 GB** *(56.5% reduction)*
* **Hardware Efficiency:** SM Utilization recovered from 38% $\rightarrow$ **70.6%** (L-BFGS).

<div align="center">
  <img src="/thesis/images/total_time_pinns.png" alt="Training time comparison" width="80%">
  <p><em>Figure 1: Total execution time (Compilation + Training) across frameworks.</em></p>
</div>

---

## 🧠 Architectures & Methods

Beyond software-level optimization, this repository implements and evaluates several mathematical reformulations and Domain Decomposition methods for PINNs.

### Network Architectures
| Architecture | Core Concept | Highlighted Result |
|---|---|---|
| **xyPINNs** | Hard-constraint ansatz via analytical functions. | Achieves exactly **100% boundary accuracy**. |
| **phiPINNs** | First-order PDE reformulation using auxiliary variables. | Eliminates expensive second-order derivative graphs. Achieves highest velocity accuracy, |
| **Two-Headed phiPINN** | Isolates physical fields ($u, v, p$) from auxiliary gradients. | Solves scale disparity, achieving highest pressure accuracy (**1.45%** $L_2$ error). |
| **tfcPINNs** | Theory of Functional Connections. | Proved highly impractical for 2D fluids due to massive training time and VRAM overhead. |

### Domain Decomposition
| Method | Strategy | Key Finding |
|---|---|---|
| **XPINNs** | Non-overlapping subdomains with strict interface continuity constraints. | Vertical splits avoiding the obstacle geometry yield exceptional accuracy. |
| **FBPINNs** | Overlapping subdomains with Partition of Unity (smooth window functions). | Prone to severe gradient pathologies in highly non-linear Navier-Stokes flows. |

<div align="center">
  <img src="/thesis/images/pinn_vs_xpinn.png" alt="Domain decomposition comparison" width="80%">
  <p><em>Figure 2: Error distribution comparison between monolithic PINNs and XPINNs.</em></p>
</div>

*Scalability Note: Even though the current reference 2D problem is too small to show the full potential of domain decomposition, the XPINN implementation still achieves a modest wall-clock speedup. This suggests that for larger domains and higher-resolution cases, XPINNs should provide substantially greater memory and compute benefits.*

---

## 📂 Repository Structure

```text
optimizing-pinns-cfd/
├── pytorch/                    # PyTorch implementations (Eager, Compile, CUDA Graphs)
│   ├── torch_train.py          # Main optimized training script
│   ├── original_train.py       # Baseline reference implementation
│   └── README.md               # PyTorch-specific documentation
├── jax/                        # JAX/Flax implementations
│   ├── pinns_train.py          # Unified framework (xyPINNs, phiPINNs, Two-Headed)
│   ├── generic_train.py        # Domain decomposition (XPINNs, FBPINNs)
│   └── README.md               # JAX-specific documentation
├── tools/                      # Experimental utilities (Batch runners, plotters)
└── thesis/                     # Full diploma thesis PDF
```

---

## 💻 Quick Start

### Requirements
* NVIDIA GPU (CUDA 12.0+)
* Python 3.10+
* *Optional but recommended:* Nsight Systems (NSYS) for profiling.

### 1. PyTorch (CUDA Graphs) - *Recommended for PyTorch users*
```bash
cd pytorch
conda env create -f environment-pytorch.yml
conda activate pytorch_pinns

python3 torch_train.py --name "torch_graphs" --mode graph --epochs 35000 --iters 1000
```

### 2. JAX (Monolithic Compilation) - *Maximum Performance*
```bash
cd jax
conda env create -f environment-jax.yml
conda activate jax_pinns

# Run a baseline Two-Headed phiPINN
python3 pinns_train.py --name "th_phi" --mode "phi" --two_headed

# Run Domain Decomposition (XPINNs)
python3 generic_train.py --name "xpinn_v" --subdomains ../configurations/subdomains/vertical.json
```

---
## 🔍 Key Technical Insights

1. **The True Bottleneck:** CPU dispatch overhead (not raw memory bandwidth) is the primary bottleneck in eager-execution PINN training.
2. **Compiler Superiority:** Monolithic AOT compilation (JAX/XLA) effectively solves this, achieving near-ideal GPU saturation (87%).
3. **PyTorch Recovery:** Utilizing `torch.cuda.graph` with static memory pools and binary masking recovers ~70%+ of theoretical throughput by bypassing the caching allocator.
4. **Network Topology:** Shallow/Wide network architectures significantly outperform Deep/Narrow ones in parallel hardware utilization, executing much faster with comparable accuracy.

---
## 📘 More information

For the complete thesis and detailed experimental results, see:

- [thesis/diploma_thesis_gr.pdf](thesis/diploma_thesis_gr.pdf)

For implementation-specific details and usage instructions, see:

- PyTorch implementation: [pytorch/README.md](pytorch/README.md)
- JAX implementation: [jax/README.md](jax/README.md)