# JAX Implementation, Architectures & Domain Decomposition

This directory contains the JAX/Flax codebase for solving the 2D cylinder flow problem using Physics-Informed Neural Networks (PINNs). 

Moving beyond the eager execution constraints of PyTorch, this implementation leverages JAX's functional programming paradigm and the **XLA (Accelerated Linear Algebra)** compiler. By combining `Flax` (neural networks), `Optax` (Adam optimization), and `Jaxopt` (L-BFGS), we achieved a fully monolithic, end-to-end compiled training loop that **eliminates CPU dispatch overhead entirely.**

---

## 📂 Directory Structure

* **`pinns_train.py`**: The unified JAX training script. Houses the baseline JAX PINN and all alternative mathematical architectures (`xyPINN`, `phiPINN`, `Two-headed phiPINN`, `tfcPINN`).
* **`generic_train.py`**: The Domain Decomposition framework. Utilizes `flax.nnx` for decoupled state management, allowing the simultaneous, isolated training of multiple sub-networks for `XPINN` and `FBPINN` topologies.

---

## 💻 Quick Start & Usage

### 1. Run the Baseline Monolithic JAX PINN
```bash
python3 pinns_train.py --name "jax_base" --mode "pinn"
```

### 2. Run Alternative Architectures (e.g., Two-Headed phiPINN)
```bash
python3 pinns_train.py --name "jax_twohead" --mode "phi" --two_headed
```

### 3. Run Domain Decomposition (e.g., XPINNs with 2 subdomains)
```bash
python3 generic_train.py --name "jax_xpinn_2" --subdomains ../configurations/subdomains/vertical.json
```

---

## ⚡ Performance Highlights (Baseline PINN)

The monolithic JAX implementation (`jax-h0`) provided massive computational gains over the original PyTorch baseline while maintaining identical physical accuracy:

* ⏱️ **Accelerated Training Time:** Reduced by over 70%, dropping from 44.38 minutes to **13.23 minutes**.
* 📉 **Drastic Memory Optimization:** Peak VRAM consumption dropped from 6.03 GB to **2.07 GB**.
* 🚀 **Maximum Hardware Efficiency:** Gross SM Utilization skyrocketed to **87.13%** (Adam) and **80.77%** (L-BFGS), indicating optimal GPU workload saturation and zero CPU bottlenecking.

---

## 🧠 Alternative Architectures

To explore the computational trade-off between graph complexity and loss landscape difficulty, four architectures were implemented within the unified `pinns_train.py` script:

| Architecture | Strategy | Outcome & Key Insights |
|---|---|---|
| **xyPINNs** | Applies an analytical *ansatz* to strictly satisfy linear boundary conditions by construction. | ✅ **Success:** Achieves exactly 100% boundary accuracy and simplifies the optimization landscape by removing competing BC loss terms. |
| **FO-PINNs (phiPINNs)** | Reformulates PDEs to a first-order system, predicting spatial gradients alongside physical variables. | ⚠️ **Mixed:** Eliminates costly second-order derivative Hessians, but single-headed networks struggle with scale disparity between velocities and gradients. Achieves the best velocity accuracy but struggles a little with pressure accuracy. |
| **Two-Headed phiPINN** | Isolates physical predictions ($u, v, p$) from auxiliary gradients using two separate output heads. | ✅ **Success:** Solves the scale disparity issue. Yielded the **highest pressure field accuracy** across all experiments ($1.45\%$ relative $L_2$ error). |
| **tfcPINNs** | Uses Theory of Functional Connections (TFC) for analytical boundary satisfaction. | ❌ **Failure (for 2D Fluids):** Predicting $N$ points requires evaluating $5N + 2$ spatial coordinates. Graph bloat resulted in ~10.45 GB VRAM usage and highly inefficient training times. |

---

## 🧩 Domain Decomposition

To address large-scale scalability, `generic_train.py` splits the computational domain into smaller subdomains, each trained by an independent neural network with its own state and optimizer.

### ✅ XPINNs (Extended PINNs)
Utilizes strictly non-overlapping subdomains stitched together via residual and average solution continuity conditions. Uses `jax.lax.stop_gradient` at interfaces to prevent inter-network gradient flow, keeping VRAM requirements exceptionally low.
> **Key Finding:** XPINNs fail if the interface cuts through the highly non-linear flow of the cylindrical obstacle. A **vertical split** that keeps the obstacle intact yields exceptional accuracy. Furthermore, shallow/wide sub-networks execute noticeably faster than deep/narrow ones due to superior GPU parallelization.

### ❌ FBPINNs (Finite Basis PINNs)
Utilizes overlapping subdomains merged via smooth window functions (Partition of Unity), eliminating explicit interface loss terms.
> **Key Finding:** Failed to converge for the Navier-Stokes equations. The highly non-linear convective terms ($u \cdot \nabla u$) interact adversely with the spatial gradients of the window functions, amplifying artificial interface errors and causing severe gradient pathologies.

---

## 🛠️ The Core JAX Engineering (How it Works)

The baseline framework translates the standard PINN algorithm into pure, stateless functions using advanced JAX features:

1. **Solving the Double-Backward Limitation:** Jacobians and Hessians are efficiently computed point-by-point using Forward-Mode AD (`jax.jvp`) and parallelized across the batch using `jax.vmap`.
2. **Monolithic AOT Compilation:** Using low-level control flow (`jax.lax.fori_loop`), the *entire* training process (Adam optimizer, Dynamic Weighting, RAR-D sampling) is encapsulated into a single function. XLA fuses this into a single static graph, completely removing Python interpreter overhead.
3. **Pre-allocation & Masking:** To support the dynamic addition of points via RAR-D without breaking XLA's strict static shape requirements, the framework utilizes maximum-capacity memory buffers and binary masking $\{0,1\}$ to zero-out padded data during loss computation.