import os
import sys
import nvtx
import time
import torch
import torch.nn as nn
from torch.func import vmap, jacrev, jacfwd

import argparse
import numpy as np
import pandas as pd
from contextlib import contextmanager

@contextmanager
def cuda_timer(name="Operation"):
    """Context manager for accurate PyTorch GPU timing."""
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    yield
    end_event.record()
    
    torch.cuda.synchronize()
    time_s = start_event.elapsed_time(end_event) / 1000
    print(f"[{name}] took {time_s:.2f} s ({time_s / 60:.2f} min)")

def generate_domain_points_rect(num_points, x_min, x_max, y_min, y_max, extras=1.2, device='cuda'):
    total_points = int(num_points * extras)
    
    x_points = torch.empty((total_points, 1), device=device).uniform_(x_min, x_max)
    y_points = torch.empty((total_points, 1), device=device).uniform_(y_min, y_max)
    
    valid_mask = (9 * (x_points - 1/9)**2 + (y_points - 1/2)**2) > (1/100)
    penalty = torch.where(valid_mask, 0.0, 10.0)
    
    noise = torch.rand((total_points, 1), device=device)
    sort_scores = penalty + noise
    
    indices = torch.argsort(sort_scores.flatten())
    
    x_masked = x_points[indices][:num_points]
    y_masked = y_points[indices][:num_points]

    return torch.cat([x_masked, y_masked], dim=1)

def generate_wall_points_rect(num_points, x_min, x_max, wall_y, device='cuda'):
    x_wall = torch.empty((num_points, 1), device=device).uniform_(x_min, x_max)
    y_wall = torch.full((num_points, 1), wall_y, device=device, dtype=torch.float32)
    return torch.cat([x_wall, y_wall], dim=1)

def generate_inlet_points_rect(num_points, y_min, y_max, device='cuda'):
    x_inlet = torch.zeros((num_points, 1), device=device)
    y_inlet = torch.empty((num_points, 1), device=device).uniform_(y_min, y_max)
    return torch.cat([x_inlet, y_inlet], dim=1)

def generate_outlet_points_rect(num_points, y_min, y_max, device='cuda'):
    x_outlet = torch.ones((num_points, 1), device=device)
    y_outlet = torch.empty((num_points, 1), device=device).uniform_(y_min, y_max)
    return torch.cat([x_outlet, y_outlet], dim=1)

def generate_obstacle_points(num_points, device='cuda'):
    steps = torch.arange(num_points, device=device, dtype=torch.float32) / num_points
    theta = steps * 2 * torch.pi
    x_boundary = 1/9 + torch.cos(theta) / 30
    y_boundary = 1/2 + torch.sin(theta) / 10
    return torch.cat([x_boundary.unsqueeze(1), y_boundary.unsqueeze(1)], dim=1)
    
def generate_train_data(num_dom, num_inlet, num_wall, num_obst, debug=True):
    xy_domain = generate_domain_points_rect(num_dom, 0.0, 1.0, 0.0, 1.0)
    assert xy_domain.shape[0] == num_dom

    in_data = generate_inlet_points_rect(num_inlet, 0.0, 1.0)
    out_data = generate_outlet_points_rect(num_inlet, 0.0, 1.0)
    w1_data = generate_wall_points_rect(num_wall, 0.0, 1.0, 0.0)
    w2_data = generate_wall_points_rect(num_wall, 0.0, 1.0, 1.0)
    obst_data = generate_obstacle_points(num_obst)

    if debug:
        print("Data shapes:")
        print(f"\t domain: {xy_domain.shape}")
        print(f"\t inlet: {in_data.shape}")
        print(f"\t outlet: {out_data.shape}")
        print(f"\t wall1: {w1_data.shape}")
        print(f"\t wall2: {w2_data.shape}")
        print(f"\t obstacle: {obst_data.shape}")

    return xy_domain, in_data, out_data, w1_data, w2_data, obst_data

class TorchPINN(nn.Module):
    def __init__(self, model_name, layers, rho=1.23, mu=1.78e-5, Re=10):
        super(TorchPINN, self).__init__()
        self.model_name = model_name
        self.rho = rho
        self.mu = mu
        self.Re = Re
        if layers is None:
            layers = [2, 60, 60, 60, 60, 60, 60, 60, 60, 3] # original architecture
        self.layers = layers

        modules = []
        for i in range(len(layers) - 1):
            modules.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers) - 2:
                modules.append(nn.Tanh())
        self.net = nn.Sequential(*modules)
        self._initialize_weights()

        self.loss_weights = nn.ParameterDict()
        weights = ['navierx', 'naviery', 'cont', 'inlet', 'outlet', 'wall1', 'wall2', 'obst']
        for w in weights:
            self.loss_weights[w] = nn.Parameter(torch.tensor(1.0, requires_grad=True))

    def _initialize_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, points):
        pred = self.net(points)
        return pred

    def neural_net_params(self):
        return list(self.net.parameters())

    def loss_weight_params(self):
        return list(self.loss_weights.values())

# torch.func produces wrong derivatives...
def create_func_derivative_fn():
    def batch_derivatives(model, xy_batch):
        def f(xy_single):
            return model(xy_single.unsqueeze(0)).squeeze(0) 

        def compute_single_point(xy_single):
            pred = f(xy_single)
            jac = jacrev(f)(xy_single)
            hess = jacfwd(jacrev(f))(xy_single)
            return pred, jac, hess

        pred, jac, hess = vmap(compute_single_point)(xy_batch)
        
        # Unpack to [N, 1]
        u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
        
        # Unpack First Derivatives [N, 1]
        u_x, u_y = jac[:, 0, 0:1], jac[:, 0, 1:2]
        v_x, v_y = jac[:, 1, 0:1], jac[:, 1, 1:2]
        p_x, p_y = jac[:, 2, 0:1], jac[:, 2, 1:2]
        
        # Unpack Hessian [N, 1]
        u_xx, u_yy = hess[:, 0, 0, 0:1], hess[:, 0, 1, 1:2]
        v_xx, v_yy = hess[:, 1, 0, 0:1], hess[:, 1, 1, 1:2]
        
        return u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy
        
    return batch_derivatives

def create_derivative_fn():
    def batch_derivatives(model, xy_batch):
        xy_batch = xy_batch.detach().requires_grad_(True)
        
        pred = model(xy_batch)
        u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
        
        ones = torch.ones_like(u)
        
        du_dxy = torch.autograd.grad(u, xy_batch, grad_outputs=ones, create_graph=True)[0]
        dv_dxy = torch.autograd.grad(v, xy_batch, grad_outputs=ones, create_graph=True)[0]
        dp_dxy = torch.autograd.grad(p, xy_batch, grad_outputs=ones, create_graph=True)[0]
        
        u_x, u_y = du_dxy[:, 0:1], du_dxy[:, 1:2]
        v_x, v_y = dv_dxy[:, 0:1], dv_dxy[:, 1:2]
        p_x, p_y = dp_dxy[:, 0:1], dp_dxy[:, 1:2]
        
        dux_dxy = torch.autograd.grad(u_x, xy_batch, grad_outputs=ones, create_graph=True)[0]
        duy_dxy = torch.autograd.grad(u_y, xy_batch, grad_outputs=ones, create_graph=True)[0]
        
        dvx_dxy = torch.autograd.grad(v_x, xy_batch, grad_outputs=ones, create_graph=True)[0]
        dvy_dxy = torch.autograd.grad(v_y, xy_batch, grad_outputs=ones, create_graph=True)[0]
        
        u_xx = dux_dxy[:, 0:1]
        u_yy = duy_dxy[:, 1:2]
        v_xx = dvx_dxy[:, 0:1]
        v_yy = dvy_dxy[:, 1:2]
        
        return u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy
        
    return batch_derivatives

def print_memory_stats(step_name): 
	allocated = torch.cuda.memory_allocated() / (1024**3)
	reserved = torch.cuda.memory_reserved() / (1024**3)
	wasted = reserved - allocated 
	
	print(f"[{step_name}]") 
	print(f" Tensors (Allocated): {allocated:.3f} GB") 
	print(f" PyTorch (Reserved): {reserved:.3f} GB") 
	print(f" Wasted / Fragmented: {wasted:.3f} GB (Ratio = {(wasted/reserved)*100:.1f}%)") 
	print("-" * 30)

def compute_total_loss(model, derivs, bc_domain, bc_sizes, Re, epoch_tensor, warmup=2000):
    u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = derivs
    
    c3 = torch.tensor(1.0 / 3.0, device=device)
    c9 = torch.tensor(1.0 / 9.0, device=device)
    c5_Re = torch.tensor(1.0 / (5.0 * Re), device=device)

    nav_stokes_x_res = (c3 * u * u_x + v * u_y) + c3 * p_x  - (c9 * u_xx + u_yy) * c5_Re
    nav_stokes_y_res = (c3 * u * v_x + v * v_y) + p_y - (c9 * v_xx + v_yy) * c5_Re
    cont_res = c3 * u_x + v_y

    #pde_mult = torch.clamp((epoch_tensor - warmup) / 5000.0, min=0.0, max=1.0)
    pde_mult = torch.tensor(1.0, device=device)
    
    nav_x_loss = pde_mult * torch.mean(nav_stokes_x_res**2)
    nav_y_loss = pde_mult * torch.mean(nav_stokes_y_res**2)
    cont_loss = pde_mult * torch.mean(cont_res**2)

    # Mega-Batching    
    pred_mega = model(bc_domain)
    pred_inlet, pred_outlet, pred_w1, pred_w2, pred_obst = torch.split(pred_mega, bc_sizes, dim=0)

    u_inlet, v_inlet = pred_inlet[:, 0:1], pred_inlet[:, 1:2]
    p_outlet = pred_outlet[:, 2:3]
    u_w1, v_w1 = pred_w1[:, 0:1], pred_w1[:, 1:2]
    u_w2, v_w2 = pred_w2[:, 0:1], pred_w2[:, 1:2]
    u_obst, v_obst = pred_obst[:, 0:1], pred_obst[:, 1:2]

    inlet_target = 6 * (bc_domain[:bc_sizes[0], 1:2] - bc_domain[:bc_sizes[0], 1:2]**2)
    inlet_loss = torch.mean((u_inlet - inlet_target)**2 + v_inlet**2)
    
    outlet_loss = torch.mean(p_outlet**2)
    wall1_loss = torch.mean(v_w1**2 + u_w1**2)
    wall2_loss = torch.mean(v_w2**2 + u_w2**2)
    obst_loss = torch.mean(v_obst**2 + u_obst**2)

    w = model.loss_weights
    weighted_loss = (
        w['navierx'] * nav_x_loss + w['naviery'] * nav_y_loss + w['cont'] * cont_loss +
        w['inlet'] * inlet_loss + w['outlet'] * outlet_loss + 
        w['wall1'] * wall1_loss + w['wall2'] * wall2_loss + w['obst'] * obst_loss
    )
    
    non_weighted_loss = (
        nav_x_loss + nav_y_loss + cont_loss + 
        inlet_loss + outlet_loss + wall1_loss + wall2_loss + obst_loss
    )

    nw_analytic = {
        "navx": nav_x_loss,
        "navy": nav_y_loss,
        "cont": cont_loss,
        "inlet": inlet_loss,
        "outlet": outlet_loss,
        "wall1": wall1_loss,
        "wall2": wall2_loss,
        "obst": obst_loss 
    }

    return weighted_loss, non_weighted_loss, nw_analytic

def compute_total_loss_padded(model, derivs, bc_domain, bc_sizes, Re, masks):
    u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = derivs
    
    c3 = 1.0 / 3.0
    c9 = 1.0 / 9.0
    c5_Re = 1.0 / (5.0 * Re)

    nav_stokes_x_res = (c3 * u * u_x + v * u_y) + c3 * p_x  - (c9 * u_xx + u_yy) * c5_Re
    nav_stokes_y_res = (c3 * u * v_x + v * v_y) + p_y - (c9 * v_xx + v_yy) * c5_Re
    cont_res = c3 * u_x + v_y

    active_dom = torch.sum(masks['dom']) + 1e-8
    nav_x_loss = torch.sum((nav_stokes_x_res**2) * masks['dom']) / active_dom
    nav_y_loss = torch.sum((nav_stokes_y_res**2) * masks['dom']) / active_dom
    cont_loss  = torch.sum((cont_res**2) * masks['dom']) / active_dom

    pred_mega = model(bc_domain)
    pred_inlet, pred_outlet, pred_w1, pred_w2, pred_obst = torch.split(pred_mega, bc_sizes, dim=0)

    u_inlet, v_inlet = pred_inlet[:, 0:1], pred_inlet[:, 1:2]
    p_outlet = pred_outlet[:, 2:3]
    u_w1, v_w1 = pred_w1[:, 0:1], pred_w1[:, 1:2]
    u_w2, v_w2 = pred_w2[:, 0:1], pred_w2[:, 1:2]
    u_obst, v_obst = pred_obst[:, 0:1], pred_obst[:, 1:2]

    inlet_target = 6 * (bc_domain[:bc_sizes[0], 1:2] - bc_domain[:bc_sizes[0], 1:2]**2)
    
    inlet_loss  = torch.sum(((u_inlet - inlet_target)**2 + v_inlet**2) * masks['in']) / (torch.sum(masks['in']) + 1e-8)
    outlet_loss = torch.sum((p_outlet**2) * masks['out']) / (torch.sum(masks['out']) + 1e-8)
    wall1_loss  = torch.sum((v_w1**2 + u_w1**2) * masks['w1']) / (torch.sum(masks['w1']) + 1e-8)
    wall2_loss  = torch.sum((v_w2**2 + u_w2**2) * masks['w2']) / (torch.sum(masks['w2']) + 1e-8)
    
    # Obstacle points do not need a mask
    obst_loss = torch.mean(v_obst**2 + u_obst**2)

    w = model.loss_weights
    weighted_loss = (
        w['navierx'] * nav_x_loss + w['naviery'] * nav_y_loss + w['cont'] * cont_loss +
        w['inlet'] * inlet_loss + w['outlet'] * outlet_loss + 
        w['wall1'] * wall1_loss + w['wall2'] * wall2_loss + w['obst'] * obst_loss
    )
    
    non_weighted_loss = nav_x_loss + nav_y_loss + cont_loss + inlet_loss + outlet_loss + wall1_loss + wall2_loss + obst_loss

    # nw_analytic = {
    #     "navx": nav_x_loss,
    #     "navy": nav_y_loss,
    #     "cont": cont_loss,
    #     "inlet": inlet_loss,
    #     "outlet": outlet_loss,
    #     "wall1": wall1_loss,
    #     "wall2": wall2_loss,
    #     "obst": obst_loss 
    # }

    return weighted_loss, non_weighted_loss #, nw_analytic

def compute_probs_and_sample(res, num_samples, k=2.0, c=0.0):
    res_k = res ** k
    err = (res_k / torch.mean(res_k)) + c
    err = err.flatten()
    err_norm = err / torch.sum(err)
    indices = torch.multinomial(err_norm, num_samples, replacement=False)
    return indices

def rard_sampling(model, batch_derivatives_fn, Re, num_dom, num_w1, num_w2, num_in, num_out,
                  cand_dom_size=10000, cand_bc_size=1000, domain_bounds=None, device='cuda'):
    if domain_bounds is None:
        domain_bounds = {'x_min': 0.0, 'x_max': 1.0, 'y_min': 0.0, 'y_max': 1.0, 'wall1_y': 0.0, 'wall2_y': 1.0}
    
    b = domain_bounds
    cand_dom = generate_domain_points_rect(cand_dom_size, b['x_min'], b['x_max'], b['y_min'], b['y_max'], device=device)
    cand_w1 = generate_wall_points_rect(cand_bc_size, b['x_min'], b['x_max'], b['wall1_y'], device=device)
    cand_w2 = generate_wall_points_rect(cand_bc_size, b['x_min'], b['x_max'], b['wall2_y'], device=device)
    cand_in = generate_inlet_points_rect(cand_bc_size, b['y_min'], b['y_max'], device=device)
    cand_out = generate_outlet_points_rect(cand_bc_size, b['y_min'], b['y_max'], device=device)

    u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = batch_derivatives_fn(model, cand_dom)
    
    c3 = torch.tensor(1.0 / 3.0, device=device)
    c9 = torch.tensor(1.0 / 9.0, device=device)
    c5_Re = torch.tensor(1.0 / (5.0 * Re), device=device)

    nav_x_res = torch.abs((c3 * u * u_x + v * u_y) + c3 * p_x - c5_Re * (c9 * u_xx + u_yy))
    nav_y_res = torch.abs((c3 * u * v_x + v * v_y) + p_y - c5_Re * (c9 * v_xx + v_yy))
    cont_res = torch.abs(c3 * u_x + v_y)
    
    res_dom = nav_x_res + nav_y_res + cont_res
    
    cand_bc_mega = torch.cat([cand_w1, cand_w2, cand_in, cand_out], dim=0)
    pred_bc_mega = model(cand_bc_mega)
    pred_w1, pred_w2, pred_in, pred_out = torch.split(pred_bc_mega, cand_bc_size, dim=0)

    u_w1, v_w1 = pred_w1[:, 0:1], pred_w1[:, 1:2]
    u_w2, v_w2 = pred_w2[:, 0:1], pred_w2[:, 1:2]
    u_in, v_in = pred_in[:, 0:1], pred_in[:, 1:2]
    p_out = pred_out[:, 2:3]

    res_w1 = torch.abs(u_w1) + torch.abs(v_w1)
    res_w2 = torch.abs(u_w2) + torch.abs(v_w2)
    
    inlet_target = 6 * (cand_in[:, 1:2] - cand_in[:, 1:2]**2)
    res_in = torch.abs(u_in - inlet_target) + torch.abs(v_in)
    
    res_out = torch.abs(p_out)

    k_val = 2.0     
    idx_dom = compute_probs_and_sample(res_dom, num_dom, k=k_val)
    idx_w1 = compute_probs_and_sample(res_w1, num_w1, k=k_val)
    idx_w2 = compute_probs_and_sample(res_w2, num_w2, k=k_val)
    idx_in = compute_probs_and_sample(res_in, num_in, k=k_val)
    idx_out = compute_probs_and_sample(res_out, num_out, k=k_val)

    return cand_dom[idx_dom], cand_w1[idx_w1], cand_w2[idx_w2], cand_in[idx_in], cand_out[idx_out]

def train_pinn_loop(model, batch_derivatives_fn, adam_net, adam_weights,
                    xy_dom, in_data, out_data, w1_data, w2_data, obst_data,
                    epochs, Re, num_new_dom, num_new_in, num_new_w,
                    rard_freq=2000, dw_freq=500, warmup=2000, 
                    rard_max=10000, dw_max=40000, mem_debug=True):
    w_loss_history = []
    nw_loss_history = []

    print("Triggering torch.compile compilation...")
    dummy_epoch_tensor = torch.tensor(0, dtype=torch.float32, device='cuda')
    dummy_derivs = batch_derivatives_fn(model, xy_dom)
    bc_domain = torch.cat([in_data, out_data, w1_data, w2_data, obst_data], dim=0)
    bc_sizes = (len(in_data), len(out_data), len(w1_data), len(w2_data), len(obst_data))

    with cuda_timer("Compilation"):
        with torch.cuda.nvtx.range("compile_loss"):
            _, _, _ = compute_total_loss(
                model, dummy_derivs, bc_domain, bc_sizes, 
                Re, dummy_epoch_tensor, warmup
            )

    if mem_debug:
        print("Cleaning PyTorch CUDA memory cache...")
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    with cuda_timer("Adam Execution"):
        with nvtx.annotate("adam_training", color="orange"):
            for epoch in range(epochs):
                epoch_tensor = torch.tensor(epoch, dtype=torch.float32, device='cuda')

                bc_domain = torch.cat([in_data, out_data, w1_data, w2_data, obst_data], dim=0)
                bc_sizes = (len(in_data), len(out_data), len(w1_data), len(w2_data), len(obst_data))

                model.zero_grad(set_to_none=True)

                # This cannot be compiled!
                with torch.cuda.nvtx.range("derivs"):
                    derivs = batch_derivatives_fn(model, xy_dom)

                # Only this part is compiled
                with torch.cuda.nvtx.range("total_loss"):
                    w_loss, nw_loss, _ = compute_total_loss(
                        model, derivs, bc_domain, bc_sizes,
                        Re, epoch_tensor, warmup=warmup
                    )
                
                with torch.cuda.nvtx.range("w_loss backward"):
                    w_loss.backward()        
                
                with torch.cuda.nvtx.range("adam_net step"):
                    adam_net.step()
                
                w_loss_history.append(w_loss.item())
                nw_loss_history.append(nw_loss.item())
                # if len(loss_history) > 15:
                #     loss_history.pop(0) 

                if (epoch % dw_freq == 0 and warmup < epoch < dw_max and len(w_loss_history) >= 10):
                    if (w_loss_history[-1] < w_loss_history[-2] < w_loss_history[-3] and 
                        w_loss_history[-1] < w_loss_history[-10]):
                        with torch.cuda.nvtx.range("dw_step"):
                            adam_weights.step()

                if epoch % rard_freq == 0 and warmup < epoch < rard_max:
                    if mem_debug: print_memory_stats(f"Epoch {epoch}")
                    with torch.cuda.nvtx.range("rard_sampling"):
                        new_dom, new_w1, new_w2, new_in, new_out = rard_sampling(model, batch_derivatives_fn, Re, 
                                                                                num_new_dom, num_new_w, num_new_w, num_new_in, num_new_in)
                        xy_dom = torch.cat([xy_dom, new_dom], dim=0)
                        in_data = torch.cat([in_data, new_in], dim=0)
                        out_data = torch.cat([out_data, new_out], dim=0)
                        w1_data = torch.cat([w1_data, new_w1], dim=0)
                        w2_data = torch.cat([w2_data, new_w2], dim=0)
                    if mem_debug: print_memory_stats(f"Epoch {epoch}")
                    
                if (epoch+1) % 1000 == 0:
                    print(f"Epoch {epoch+1}: Loss = {w_loss.item():.4f}, NW-Loss = {nw_loss.item()}")

    return model, w_loss_history, nw_loss_history

def train_pinn_loop_graph(model, batch_derivatives_fn, adam_net, adam_weights,
                          xy_dom, in_data, out_data, w1_data, w2_data, obst_data,
                          epochs, Re, num_new_dom, num_new_in, num_new_w,
                          rard_freq=2000, dw_freq=500, warmup=0, 
                          rard_max=10000, dw_max=40000, mem_debug=True):
    
    print("Pre-allocating Static Memory for CUDA Graphs...")
    
    rard_steps = max(0, (rard_max - warmup) // rard_freq)
    MAX_DOM = len(xy_dom) + (num_new_dom * rard_steps)
    MAX_IN = len(in_data) + (num_new_in * rard_steps)
    MAX_OUT = len(out_data) + (num_new_in * rard_steps)
    MAX_W1 = len(w1_data) + (num_new_w * rard_steps)
    MAX_W2 = len(w2_data) + (num_new_w * rard_steps)
    MAX_OBST = len(obst_data) # Static

    s_xy_dom = torch.zeros((MAX_DOM, 2), device='cuda')
    s_in_data = torch.zeros((MAX_IN, 2), device='cuda')
    s_out_data = torch.zeros((MAX_OUT, 2), device='cuda')
    s_w1_data = torch.zeros((MAX_W1, 2), device='cuda')
    s_w2_data = torch.zeros((MAX_W2, 2), device='cuda')
    s_obst_data = obst_data.clone()

    masks = {
        'dom': torch.zeros((MAX_DOM, 1), device='cuda'),
        'in': torch.zeros((MAX_IN, 1), device='cuda'),
        'out': torch.zeros((MAX_OUT, 1), device='cuda'),
        'w1': torch.zeros((MAX_W1, 1), device='cuda'),
        'w2': torch.zeros((MAX_W2, 1), device='cuda')
    }

    active = {'dom': len(xy_dom), 'in': len(in_data), 'out': len(out_data), 'w1': len(w1_data), 'w2': len(w2_data)}

    s_xy_dom[:active['dom']] = xy_dom
    s_in_data[:active['in']] = in_data
    s_out_data[:active['out']] = out_data
    s_w1_data[:active['w1']] = w1_data
    s_w2_data[:active['w2']] = w2_data

    total_data_bytes = (
        s_xy_dom.element_size() * s_xy_dom.nelement() +
        s_in_data.element_size() * s_in_data.nelement() +
        s_out_data.element_size() * s_out_data.nelement() +
        s_w1_data.element_size() * s_w1_data.nelement() +
        s_w2_data.element_size() * s_w2_data.nelement() +
        s_obst_data.element_size() * s_obst_data.nelement()
    )
    total_data_gb = total_data_bytes / (1024**3)
    print(f"Data Tensors Memory: {total_data_gb:.3f} GB")

    for key in masks:
        masks[key][:active[key]] = 1.0

    static_bc_sizes = (MAX_IN, MAX_OUT, MAX_W1, MAX_W2, MAX_OBST)
    
    # Dummy tensors to read outputs from the graph
    static_w_loss_out = torch.tensor(0.0, device='cuda')
    static_nw_loss_out = torch.tensor(0.0, device='cuda')
    static_epoch = torch.tensor(0.0, device='cuda')

    print("Warming up Graphs...")
    with cuda_timer("Adam Graph Preparation"):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                adam_net.zero_grad(set_to_none=False)
                adam_weights.zero_grad(set_to_none=False)
                bc_domain = torch.cat([s_in_data, s_out_data, s_w1_data, s_w2_data, s_obst_data], dim=0)
                derivs = batch_derivatives_fn(model, s_xy_dom)
                l, nw_l = compute_total_loss_padded(model, derivs, bc_domain, static_bc_sizes, Re, masks)
                l.backward()
                adam_net.step()
                adam_weights.step()
        torch.cuda.current_stream().wait_stream(s)

        print("Capturing Math Graph")
        g_math = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_math):
            adam_net.zero_grad(set_to_none=False)
            adam_weights.zero_grad(set_to_none=False)
            bc_domain = torch.cat([s_in_data, s_out_data, s_w1_data, s_w2_data, s_obst_data], dim=0)
            derivs = batch_derivatives_fn(model, s_xy_dom)
            
            with nvtx.annotate("total_loss", color="red"):
                l_w, l_nw = compute_total_loss_padded(model, derivs, bc_domain, static_bc_sizes, Re, masks)
            
            static_w_loss_out.copy_(l_w)
            static_nw_loss_out.copy_(l_nw)
            
            with nvtx.annotate("backward_loss", color="blue"):
                l_w.backward()
        pool_stats = torch.cuda.memory_stats()
        graph_mempool_bytes = pool_stats.get('active_bytes.all.allocated', 0)
        print(f"CUDA Graph Internal Mempool: {graph_mempool_bytes / (1024**3):.3f} GB")

    w_loss_history, nw_loss_history = [], []

    # Helper function for in-place injection
    def inject(static_arr, mask_arr, new_data, key):
        start = active[key]
        end = start + len(new_data)
        static_arr[start:end] = new_data.detach()
        mask_arr[start:end] = 1.0
        active[key] = end

    if mem_debug:
        print("Cleaning PyTorch CUDA memory cache...")
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    with cuda_timer("Adam Fast Execution"):
        with nvtx.annotate("adam_training", color="orange"):
            for epoch in range(epochs):
                static_epoch.fill_(epoch)

                g_math.replay()

                with nvtx.annotate("step_adam_net", color="green"):
                    adam_net.step()

                if (epoch % dw_freq == 0 and warmup < epoch < dw_max and len(w_loss_history) >= 10):
                    if (w_loss_history[-1] < w_loss_history[-2] < w_loss_history[-3] and 
                        w_loss_history[-1] < w_loss_history[-10]):
                        adam_weights.step()

                current_w_loss = static_w_loss_out.item()
                current_nw_loss = static_nw_loss_out.item()
                w_loss_history.append(current_w_loss)
                nw_loss_history.append(current_nw_loss)

                if (epoch + 1) % 1000 == 0:
                    print(f"Epoch {epoch+1}: Loss = {current_w_loss:.4f}, NW-Loss = {current_nw_loss:.4f}")

                # Eager RAR-D phase
                if epoch % rard_freq == 0 and warmup < epoch < rard_max:
                    if mem_debug: print_memory_stats(f"Epoch {epoch}")
                    print(f"Executing In-Place Eager RAR-D at Epoch {epoch}...")
                    
                    new_dom, new_w1, new_w2, new_in, new_out = rard_sampling(
                        model, batch_derivatives_fn, Re, num_new_dom, num_new_w, num_new_w, num_new_in, num_new_in
                    )

                    inject(s_xy_dom, masks['dom'], new_dom, 'dom')
                    inject(s_in_data, masks['in'], new_in, 'in')
                    inject(s_out_data, masks['out'], new_out, 'out')
                    inject(s_w1_data, masks['w1'], new_w1, 'w1')
                    inject(s_w2_data, masks['w2'], new_w2, 'w2')
                    if mem_debug: print_memory_stats(f"Epoch {epoch}")

    final_data = {
        'dom': s_xy_dom[:active['dom']],
        'in': s_in_data[:active['in']],
        'out': s_out_data[:active['out']],
        'w1': s_w1_data[:active['w1']],
        'w2': s_w2_data[:active['w2']],
        'obst': s_obst_data
    }

    return model, w_loss_history, nw_loss_history, final_data

def calculate_relative_l2_error(model, data, H, L, Umean, rho):    
    valid_mask = ~torch.isnan(data).any(dim=1)
    clean_data = data[valid_mask]
    
    num_nans = data.shape[0] - clean_data.shape[0]
    if num_nans > 0:
        print(f"\t>>> Filtered {num_nans} NaN points from COMSOL grid.")
        
    data = clean_data

    x_star = data[:, 0:1] / L
    y_star = data[:, 1:2] / H
    vel_mag_comsol = data[:, 2:3] / Umean
    p_comsol_star = data[:, 3:4] / (rho * Umean**2)

    with torch.no_grad():
        pred = model(torch.hstack([x_star, y_star]))
        u_pinn, v_pinn, p_pinn = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
        
    vel_mag_pinn = torch.sqrt(u_pinn**2 + v_pinn**2)

    error_vel = torch.linalg.norm(vel_mag_pinn - vel_mag_comsol) / torch.linalg.norm(vel_mag_comsol)
    error_p = torch.linalg.norm(p_pinn - p_comsol_star) / torch.linalg.norm(p_comsol_star)

    return error_vel.item(), error_p.item()

def evaluate_l2_model(model, Re=10, device="cuda"):
    H = 1.0
    L = 3*H
    R = 0.1*H
    rho = model.rho
    mu = model.mu
    Umean = (mu*Re)/(2*rho*R)
    raw_data_df = pd.read_csv(f"/home/users/nspyrop/flow_pinn/acc_analysis/data/raw/comsol_solution_Re_{Re}.csv")  
    comsol_tensor = torch.tensor(
        raw_data_df[['x', 'y', 'U', 'p']].values, 
        dtype=torch.float32, 
        device=device
    )
    error_vel, error_p = calculate_relative_l2_error(model, comsol_tensor, H, L, Umean, rho)
    print(f"Relative L2 Error in Velocity Magnitude: {error_vel * 100:.3f}%")
    print(f"Relative L2 Error in Pressure: {error_p * 100:.3f}%")

def evaluate_loss_model(model, epoch_tensor, ds_path="/home/users/nspyrop/flow_pinn/domain_decomposition/data/test-1_full.npz", 
                        Re=10, device="cuda"):
    data = np.load(ds_path)
    dom_data = torch.from_numpy(data["dom_data"]).to(device)
    in_data = torch.from_numpy(data["in_data"]).to(device)
    out_data = torch.from_numpy(data["out_data"]).to(device)
    w1_data = torch.from_numpy(data["w1_data"]).to(device)
    w2_data = torch.from_numpy(data["w2_data"]).to(device)
    obst_data = torch.from_numpy(data["obst_data"]).to(device)
    
    derivs = batch_derivatives_fn(model, dom_data)

    bc_points = torch.cat([in_data, out_data, w1_data, w2_data, obst_data], dim=0)
    bc_sizes = (len(in_data), len(out_data), len(w1_data), len(w2_data), len(obst_data))

    _, nw_total, nw = compute_total_loss(model, derivs, bc_points, bc_sizes, Re, epoch_tensor)
    navx, navy, cont = nw["navx"].item(), nw["navy"].item(), nw["cont"].item()
    pde = navx+navy+cont
    inlet, outlet, w1, w2 = nw["inlet"].item(), nw["outlet"].item(), nw["wall1"].item(), nw["wall2"].item()
    obst = nw["obst"].item()
    total = nw_total.item()

    from textwrap import dedent
    print(dedent(f"""
        Loss Breakdown
        ==============================
        PDE Loss        : {pde:12.6e}
            navx        : {navx:12.6e}
            navy        : {navy:12.6e}
            continuity  : {cont:12.6e}
        ------------------------------
        inlet           : {inlet:12.6e}
        outlet          : {outlet:12.6e}
        wall1           : {w1:12.6e}
        wall2           : {w2:12.6e}
        obstacle        : {obst:12.6e}
        ==============================
        Total Loss      : {total:12.6e}
        ==============================
        """)
    )

if __name__ == "__main__":
    print("Checking for CUDA availability...")
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available!")
    device = torch.device("cuda")
    print(f"CUDA is available. Using device: {device}")

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    RANDOM_SEED = 42
    torch.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", "-n", type=str, required=True)
    parser.add_argument("--epochs", "-e", type=int, default=35000)
    parser.add_argument("--iters", "-i", type=int, default=1000)
    parser.add_argument("--warmup", "-w", type=int, default=0)
    parser.add_argument("--history_size", "-hs", type=int, default=10)
    parser.add_argument("--re", type=int, default=10)
    parser.add_argument("--rard_f", type=int, default=2000)
    parser.add_argument("--rard_max", type=int, default=35000)
    parser.add_argument("--dw_f", type=int, default=500)
    parser.add_argument("--dw_max", type=int, default=35000)
    parser.add_argument("--n_dom", type=int, default=40000)
    parser.add_argument("--n_wall", type=int, default=500)
    parser.add_argument("--n_inlet", type=int, default=1500)
    parser.add_argument("--n_obst", type=int, default=100)
    parser.add_argument("--n_new_dom", type=int, default=350)
    parser.add_argument("--n_new_w", type=int, default=7)
    parser.add_argument("--n_new_in", type=int, default=10)
    parser.add_argument("--w_lr", type=float, default=1.0)
    parser.add_argument("--max_iter", type=int, default=20)
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--mp", action="store_true")
    parser.add_argument("--mode", type=str, choices=["default", "compile", "graph"], default="default", 
                        help="Execution mode: 'default', 'compile' (torch.compile), or 'graph' (CUDA graphs)")
    parser.add_argument("--mem_debug", action="store_true")
    args = parser.parse_args()

    for arg, value in vars(args).items():
        print(f"{arg:>15} : {value}")

    if args.mode == "compile":
        print("Applying torch.compile to compute_total_loss...")
        compute_total_loss = torch.compile(
            compute_total_loss, 
            dynamic=True, 
            mode="max-autotune", 
            fullgraph=True
        )

    epochs = args.epochs
    iters = args.iters
    if args.nsys: # just to be safe
        epochs = 20
        iters = 20

    Re = args.re

    xy_domain, in_data, out_data, w1_data, w2_data, obst_data = generate_train_data(args.n_dom, args.n_inlet, args.n_wall, args.n_obst)

    model = TorchPINN(args.name, None).to(device)
    # This line also produces "RuntimeError: torch.compile with aot_autograd does not currently support double backward"
    # model = torch.compile(model) 
    print(f"Initialized {model.model_name}")

    batch_derivatives_fn = create_derivative_fn()

    if args.mp:
        torch.set_float32_matmul_precision('high')

    adam_net = torch.optim.Adam(model.neural_net_params(), lr=1e-3, capturable=True)
    adam_weights = torch.optim.Adam(model.loss_weight_params(), lr=args.w_lr, maximize=True, capturable=True)

    train_kwargs = dict(
        model=model, batch_derivatives_fn=batch_derivatives_fn, adam_net=adam_net, adam_weights=adam_weights,
        xy_dom=xy_domain, in_data=in_data, out_data=out_data, w1_data=w1_data, w2_data=w2_data, obst_data=obst_data,
        epochs=epochs, Re=Re, num_new_dom=args.n_new_dom, num_new_in=args.n_new_in, num_new_w=args.n_new_w,
        rard_freq=args.rard_f, rard_max=args.rard_max, dw_freq=args.dw_f, dw_max=args.dw_max, warmup=args.warmup,
        mem_debug=args.mem_debug
    )

    if args.mode == "graph":
        model, w_loss_history, nw_loss_history, final_data = train_pinn_loop_graph(**train_kwargs)
    else:
        model, w_loss_history, nw_loss_history = train_pinn_loop(**train_kwargs)
    
    # Save and evaluate Adam model
    if not args.nsys:
        save_dir = f"/home/users/nspyrop/flow_pinn/pytorch/runs/{args.name}"
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(), f"{save_dir}/{args.name}_adam")
        print("Adam model saved!")

    for name, param in model.loss_weights.items():
        print(f"{name}: {param.detach().cpu()}")

    if not args.nsys:
        evaluate_l2_model(model)

    if args.mem_debug: print_memory_stats("Adam final")

    print("Starting LBFGS Optimization Phase...")
    
    if args.mp:
        torch.set_float32_matmul_precision('highest')

    optimizer_lbfgs = torch.optim.LBFGS(
        model.neural_net_params(),
        lr=1.0,
        max_iter=args.max_iter,
        tolerance_grad=1e-9,
        tolerance_change=1e-9,
        history_size=args.history_size,
        line_search_fn="strong_wolfe"
    )

    lbfgs_logs = {'weighted': 0.0, 'non_weighted': 0.0}
    fixed_epoch_tensor = torch.tensor(epochs + 1000, dtype=torch.float32, device='cuda')

    if args.mode == "graph":
        lbfgs_dom = final_data['dom'].detach().clone().contiguous()
        lbfgs_dom.requires_grad_(True)
        fixed_bc_domain = torch.cat([
            final_data['in'].detach().clone(), 
            final_data['out'].detach().clone(), 
            final_data['w1'].detach().clone(), 
            final_data['w2'].detach().clone(), 
            final_data['obst'].detach().clone()
        ], dim=0).contiguous()
        fixed_bc_sizes = (len(final_data['in']), len(final_data['out']), len(final_data['w1']), len(final_data['w2']), len(final_data['obst']))

        dummy_masks = {
            'dom': torch.ones((len(lbfgs_dom), 1), device='cuda'),
            'in': torch.ones((len(final_data['in']), 1), device='cuda'),
            'out': torch.ones((len(final_data['out']), 1), device='cuda'),
            'w1': torch.ones((len(final_data['w1']), 1), device='cuda'),
            'w2': torch.ones((len(final_data['w2']), 1), device='cuda')
        }

        static_lbfgs_w_loss = torch.tensor(0.0, device='cuda')
        static_lbfgs_nw_loss = torch.tensor(0.0, device='cuda')

        print("Warming up L-BFGS Graph...")
        with cuda_timer("L-BFGS Graph Preparation"):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    model.zero_grad(set_to_none=False)
                    derivs = batch_derivatives_fn(model, lbfgs_dom)
                    l, nw_l = compute_total_loss_padded(model, derivs, fixed_bc_domain, fixed_bc_sizes, Re, dummy_masks)
                    l.backward()
            torch.cuda.current_stream().wait_stream(s)

            print("Capturing L-BFGS Closure Graph...")
            g_lbfgs = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_lbfgs):
                model.zero_grad(set_to_none=False)
                derivs = batch_derivatives_fn(model, lbfgs_dom)
                l_w, l_nw = compute_total_loss_padded(
                    model, derivs, fixed_bc_domain, fixed_bc_sizes, Re, dummy_masks
                )
                static_lbfgs_w_loss.copy_(l_w)
                static_lbfgs_nw_loss.copy_(l_nw)
                l_w.backward()

        def closure():            
            g_lbfgs.replay()
            
            lbfgs_logs["weighted"] = static_lbfgs_w_loss.item()
            lbfgs_logs["non_weighted"] = static_lbfgs_nw_loss.item()

            return static_lbfgs_w_loss
    else:
        # LBFGS runs at the end, so lock the epoch_tensor at a value beyond the warmup
        fixed_bc_domain = torch.cat([in_data, out_data, w1_data, w2_data, obst_data], dim=0)
        fixed_bc_sizes = (len(in_data), len(out_data), len(w1_data), len(w2_data), len(obst_data))

        def closure():
            model.zero_grad(set_to_none=True)
            
            with torch.cuda.nvtx.range("derivs_lbfgs"):
                derivs = batch_derivatives_fn(model, xy_domain)
            
            with torch.cuda.nvtx.range("loss_lbfgs"):
                w_loss, nw_loss, _ = compute_total_loss(
                    model, derivs, fixed_bc_domain, fixed_bc_sizes, 
                    Re, fixed_epoch_tensor
                )
            
            with torch.cuda.nvtx.range("w_loss_lbfgs backward"):
                w_loss.backward()

            lbfgs_logs["weighted"] = w_loss.item()
            lbfgs_logs["non_weighted"] = nw_loss.item()

            return w_loss
    
    w_loss_lbfgs = []
    nw_loss_lbfgs = []

    if args.mem_debug: print_memory_stats("Before first LBFGS step")
    with cuda_timer("LBFGS Execution"):
        with nvtx.annotate("lbfgs_train", color="yellow"):
            for iteration in range(iters):
                # The step function calls the closure multiple times to perform the line search
                with nvtx.annotate("step_lbfgs", color="green"):
                    optimizer_lbfgs.step(closure)

                loss_val = lbfgs_logs['weighted']
                non_w_loss_val = lbfgs_logs['non_weighted']
                
                w_loss_lbfgs.append(loss_val)
                nw_loss_lbfgs.append(non_w_loss_val)

                if iteration == 0 and args.mem_debug:
                    print_memory_stats("First LBFGS step finished")

                if (iteration+1) % 100 == 0:
                    print(f"LBFGS Iteration {iteration+1}: NW-Loss = {non_w_loss_val:.6f}, W-Loss = {loss_val:.6f}")
                    if args.mem_debug: print_memory_stats(f"LBFGS {iteration+1}")
        
    peak_vram_bytes = torch.cuda.max_memory_allocated(device)
    peak_vram_gb = peak_vram_bytes / (1024 ** 3)
    print(f"\n\nPeak VRAM Allocated: {peak_vram_gb:.3f} GB\n\n")

    if args.mem_debug: print_memory_stats("LBFGS final")

    if args.nsys:
        print("Nsys mode is ON. Exiting.")
        sys.exit(0)

    torch.save(model.state_dict(), f"{save_dir}/{args.name}_final")
    print("LBFGS model saved!")

    loss_dict = {
        "w_loss_adam": np.array(w_loss_history),
        "nw_loss_adam": np.array(nw_loss_history),
        "w_loss_lbfgs": np.array(w_loss_lbfgs),
        "nw_loss_lbfgs": np.array(nw_loss_lbfgs)
    }
    np.savez(f"{save_dir}/loss.npz", **loss_dict)
    print("Saved loss history.")

    evaluate_loss_model(model, fixed_epoch_tensor)
    evaluate_l2_model(model)

    print("Okay, bye.")
