import os
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx

import argparse
import pandas as pd
from train_utils import JaxPINN, create_derivative_fn

def load_model(model_dir, network_layers, activation):
    checkpointer = ocp.StandardCheckpointer()
    empty_model = JaxPINN(network_layers, nnx.Rngs(42), activation=activation)
    graphdef, empty_state = nnx.split(empty_model)
    path_final = os.path.join(model_dir, f"{os.path.basename(model_dir)}_0_final")
    if not os.path.exists(path_final): raise FileNotFoundError("No model found!")
    restored_state = checkpointer.restore(path_final, empty_state)
    return nnx.merge(graphdef, restored_state)

def analyze(model, test_data, batch_derivatives_fn):
    print("\n" + "="*65)
    print(" SCALE DISPARITY ANALYSIS (Empirical Justification for Two-Head)")
    print("="*65)
    
    preds = batch_derivatives_fn(model, test_data, False)
    
    u, v, p = preds[0], preds[1], preds[2]
    
    u_x, u_y = preds[3], preds[4]
    v_x, v_y = preds[5], preds[6]
    
    variables = {
        "u": u, 
        "v": v, 
        "p": p,
        "phi1 (u_x)": u_x, 
        "phi2 (u_y)": u_y, 
        "phi3 (v_x)": v_x, 
        "phi4 (v_y)": v_y
    }
    
    print(f"{'Variable':<12} | {'Min':>10} | {'Max':>10} | {'Mean Abs':>10} | {'Std Dev':>10}")
    print("-" * 65)
    
    results = {}
    for name, val in variables.items():
        val_flat = val.flatten()
        
        v_min = jnp.min(val_flat).item()
        v_max = jnp.max(val_flat).item()
        v_mean_abs = jnp.mean(jnp.abs(val_flat)).item()
        v_std = jnp.std(val_flat).item()
        
        results[name] = {"min": v_min, "max": v_max, "mean_abs": v_mean_abs, "std": v_std}
        
        print(f"{name:<12} | {v_min:10.4f} | {v_max:10.4f} | {v_mean_abs:10.4f} | {v_std:10.4f}")
        
        if name == "p":
            print("-" * 65)
            
    print("=" * 65 + "\n")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True, help="Experiment name prefix (e.g., 'adam-fbpinn-xy-3')")
    parser.add_argument("--layers", type=int, default=8, help="Number of hidden layers")
    parser.add_argument("--neurons", type=int, default=60, help="Number of neurons per layer")
    parser.add_argument("--activation", type=str, default="tanh", help="Activation function")
    parser.add_argument("--comsol_path", type=str, default="/home/users/nspyrop/flow_pinn/acc_analysis/data/raw/comsol_solution_Re_10.csv")
    args = parser.parse_args()

    Re = 10
    model_dir = f"/home/users/nspyrop/flow_pinn/experiments/{args.name}"

    network_layers = (2, *([args.neurons] * args.layers), 3)

    H = 1.0       
    L = 3.0 * H   
    R = 0.1 * H   
    rho = 1.23    
    mu = 1.78e-5  
    Umean = (mu * Re) / (2 * rho * R)
    
    # Physical Cylinder Coordinates
    cyl_x_phys = H / 3.0
    cyl_y_phys = H / 2.0

    df = pd.read_csv(args.comsol_path).dropna(subset=['x', 'y', 'U', 'p'])
    
    x_star = df['x'].values / L
    y_star = df['y'].values / H
    
    model = load_model(model_dir, network_layers, args.activation)
    batch_derivatives_fn = create_derivative_fn()
    analyze(model, jnp.column_stack([x_star, y_star]), batch_derivatives_fn)

