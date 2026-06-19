# JAX Implementation, Alternative Architectures & Domain Decomposition

This directory contains the JAX/Flax codebase for solving the 2D cylinder flow problem using Physics-Informed Neural Networks (PINNs). 

Moving beyond the eager execution constraints of PyTorch, this implementation leverages JAX's functional programming paradigm and the **XLA (Accelerated Linear Algebra)** compiler. By combining `Flax` (for neural networks), `Optax` (for Adam optimization), and `Jaxopt` (for L-BFGS), we achieved a fully monolithic, end-to-end compiled training loop that eliminates CPU dispatch overhead entirely.

Furthermore, this directory houses a comprehensive suite of alternative network architectures and distributed domain decomposition strategies designed to optimize the loss landscape and improve scalability.

---

## 1. The Core JAX Framework (Monolithic AOT)

The baseline JAX framework translates the standard PINN algorithm into pure, stateless functions. Key engineering solutions include:

* **Solving the Double-Backward Limitation:** Unlike PyTorch's compiler, JAX seamlessly handles the second-order spatial derivatives required by the Navier-Stokes equations. Jacobians and Hessians are efficiently computed point-by-point using Forward-Mode AD (`jax.jvp`) and parallelized across the batch using `jax.vmap`.
* **Monolithic Ahead-of-Time (AOT) Compilation:** Using low-level control flow (`jax.lax.fori_loop`), the *entire* training process, including the Adam optimizer, Dynamic Weighting, and RAR-D sampling, is encapsulated into a single function. The XLA compiler fuses these operations into a single static graph, completely removing the overhead from the Python interpreter during execution.
* **Pre-allocation & Masking:** To support the dynamic addition of points via RAR-D without breaking XLA's static shape requirements, the framework utilizes maximum-capacity memory buffers and binary masking $\{0,1\}$ to zero-out padded data during loss computation.

## 2. Alternative Architectures

To explore the computational trade-off between graph complexity and loss landscape difficulty, three alternative architectures were implemented within the unified JAX framework:

* **xyPINNs (Hard Constraints):** This architecture applies an analytical *ansatz* to the network's output, forcing it to strictly satisfy linear boundary conditions (inlet, outlet, walls) by construction. It achieves 100% boundary accuracy and simplifies the optimization landscape by removing competing loss terms.
* **FO-PINNs / phiPINNs (First-Order PINNs):** Eliminates costly second-order derivatives (Hessians) by reformulating the PDEs into a first-order system. The network predicts auxiliary variables (spatial gradients) alongside physical variables, guided by compatibility constraints. 
  * *Two-Headed phiPINN:* Because spatial derivatives exhibit a significantly larger variance than physical variables, a new network was designed. This two-headed approach isolates physical predictions from auxiliary gradients, yielding the highest pressure field accuracy across all experiments ($1.45\%$ relative $L_2$ error).
* **tfcPINNs (Deep TFC):** Based on the Theory of Functional Connections, this approach analytically satisfies boundaries via constrained expressions. However, for a 2D domain, predicting $N$ points requires evaluating $5N + 2$ spatial coordinates. This massive graph bloat resulted in $\sim 10.45$ GB of VRAM consumption and highly inefficient training times, proving it impractical for 2D fluids.

## 3. Domain Decomposition

To address large-scale scalability, a decoupled framework was developed to split the computational domain into smaller subdomains, each trained by an independent neural network with its own state and optimizer.

* **XPINNs (Extended PINNs):** Utilizes strictly non-overlapping subdomains stitched together via residual and average solution continuity conditions. `jax.lax.stop_gradient` is heavily utilized at the interfaces to prevent gradient flow between neighboring networks, keeping VRAM requirements exceptionally low.
  * *Key Finding:* XPINNs fail if the interface cuts through the non-linear flow of the cylindrical obstacle. A vertical split that keeps the obstacle intact yields exceptional accuracy. Furthermore, shallow/wide sub-networks execute noticeably faster than deep/narrow ones due to superior GPU parallelization.
* **FBPINNs (Finite Basis PINNs):** Utilizes overlapping subdomains merged via smooth window functions (Partition of Unity), eliminating explicit interface loss terms. 
  * *Key Finding:* This method failed to converge for the Navier-Stokes equations. The highly non-linear convective terms ($u \cdot \nabla u$) interact adversely with the spatial gradients of the window functions, amplifying artificial interface errors and causing severe gradient pathologies.

---

## Performance Highlights

The monolithic JAX implementation (`jax-baseline`) provided massive computational gains over the original PyTorch baseline while maintaining identical physical accuracy:

* **Accelerated Training Time:** Reduced by more than a third, dropping from 44.38 minutes to **13.23 minutes**.
* **Drastic Memory Optimization:** Peak VRAM consumption dropped from 6.03 GB to **2.07 GB**.
* **Hardware Efficiency:** Gross SM Utilization skyrocketed to **87.13%** (Adam) and **80.77%** (L-BFGS), indicating optimal GPU workload saturation and zero CPU bottlenecking.

---

## Directory Structure & Files

* **`pinns_train.py`**: The unified JAX training script. It contains the logic for the baseline JAX PINN as well as the alternative mathematical architectures (`xyPINN`, `phiPINN`, `Two-headed phiPINN`, and `tfcPINN`).
* **`generic_train.py`**: The Domain Decomposition training framework. This script utilizes `flax.nnx` for decoupled state management, allowing the simultaneous, isolated training of multiple sub-networks for the `XPINN` and `FBPINN` topologies.
