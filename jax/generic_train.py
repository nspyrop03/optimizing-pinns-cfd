import os
import sys
import time
import json
import nvtx

import jax
import jax.numpy as jnp
import optax
import jaxopt
import argparse
import orbax.checkpoint as ocp

import numpy as np
import pandas as pd

from flax import nnx
from flax import struct

from dataclasses import dataclass as configclass, fields

from train_utils import *

@configclass
class Config(BaseConfig):
    subdomains: str = None

    n_interface: int = 500
    
    clip_grads: float = 10.0

    adam_only: bool = False
    eval_only: bool = False
    
    fbpinn: bool = False
    overlap: float = 0.2
    lbfgs_outer: int = 20

    dataset_dir: str = "/home/users/nspyrop/flow_pinn/domain_decomposition/data/test"
    
@struct.dataclass
class TrainState:
    id: int

    # Includes: model, weights, adam_m, adam_w
    graphdef: nnx.GraphDef
    nnx_state: nnx.State
    
    data: DomainData
    loss_history: jnp.ndarray

    def debug_python(self):
        model, _, _, _ = nnx.merge(self.graphdef, self.nnx_state)

        print(f"TrainState({self.id}):")
        print(f"\tJaxPINN: {model.layers}, {model.activation_fn}")
        print(f"\tDomain: {self.data.xy_pad.shape}, {self.data.active_dom}")
        print(f"\tInlet: {self.data.in_pad.shape}, {self.data.active_in}")
        print(f"\tOutlet: {self.data.out_pad.shape}, {self.data.active_out}")
        print(f"\tWall1: {self.data.w1_pad.shape}, {self.data.active_w1}")
        print(f"\tWall2: {self.data.w2_pad.shape}, {self.data.active_w2}")
        print(f"\tObstacle: {self.data.obst_data.shape}")
        print(f"\tLoss History: {self.loss_history.shape}")

@struct.dataclass
class InterfacePair:
    id_A: int
    id_B: int
    points: jnp.ndarray

    def debug_python(self):
        print(f"InterfacePair({self.id_A}, {self.id_B})")
        print(f"\tPoints: {self.points.shape}")

def create_fbpinn_ansatz(graphdefs_dict, domain_rects_dict, overlap, xy=False):
    overlap_val = float(overlap)
    neighbors_map = {}
    
    for sid_a, rect_a in domain_rects_dict.items():
        e_xmin_a = max(0.0, float(rect_a.x_min) - overlap_val / 2.0)
        e_xmax_a = min(1.0, float(rect_a.x_max) + overlap_val / 2.0)
        e_ymin_a = max(0.0, float(rect_a.y_min) - overlap_val / 2.0)
        e_ymax_a = min(1.0, float(rect_a.y_max) + overlap_val / 2.0)
        
        neighbors = []
        for sid_b, rect_b in domain_rects_dict.items():
            e_xmin_b = max(0.0, float(rect_b.x_min) - overlap_val / 2.0)
            e_xmax_b = min(1.0, float(rect_b.x_max) + overlap_val / 2.0)
            e_ymin_b = max(0.0, float(rect_b.y_min) - overlap_val / 2.0)
            e_ymax_b = min(1.0, float(rect_b.y_max) + overlap_val / 2.0)
            
            # Overlapping bounding box check
            if not (e_xmax_a < e_xmin_b or e_xmin_a > e_xmax_b or e_ymax_a < e_ymin_b or e_ymin_a > e_ymax_b):
                neighbors.append(sid_b)
                
        neighbors_map[sid_a] = neighbors

    def ansatz(eval_pts, states_dict, active_sid=None, use_fast_math=False):
        raw_blended_pred = jnp.zeros((eval_pts.shape[0], 3), dtype=jnp.float32)
        
        if active_sid is not None:
            sids_to_evaluate = neighbors_map[active_sid]
        else:
            sids_to_evaluate = list(graphdefs_dict.keys())

        for sid in sids_to_evaluate:
            m = nnx.merge(graphdefs_dict[sid], states_dict[sid])
            rect = domain_rects_dict[sid]
            
            e_xmin, e_xmax, e_ymin, e_ymax = get_extended_bounds(rect, overlap)
            
            omega = window_function(
                eval_pts[:, 0], eval_pts[:, 1], 
                e_xmin, e_xmax, e_ymin, e_ymax
            )
            
            x_mu = (e_xmax + e_xmin) / 2.0
            x_sd = (e_xmax - e_xmin) / 2.0
            y_mu = (e_ymax + e_ymin) / 2.0
            y_sd = (e_ymax - e_ymin) / 2.0
            
            x_norm = (eval_pts[:, 0:1] - x_mu) / x_sd
            y_norm = (eval_pts[:, 1:2] - y_mu) / y_sd
            normalized_pts = jnp.hstack([x_norm, y_norm])
            
            raw_pred = m(normalized_pts, use_fast_math=use_fast_math) * 2.0
            raw_blended_pred += raw_pred * omega[:, None]
        if xy:            
            x, y = eval_pts[:, 0:1], eval_pts[:, 1:2] 
            u_raw, v_raw, p_raw = raw_blended_pred[:, 0:1], raw_blended_pred[:, 1:2], raw_blended_pred[:, 2:3]

            inlet = 6.0 * y * (1.0 - y)
            
            dist_x = jnp.tanh(10.0 * x)
            dist_y = y * (1.0 - y)
            
            u_final = (dist_x * dist_y) * u_raw + inlet
            v_final = (dist_x * dist_y) * v_raw
            
            p_final = (1.0 - x) * p_raw

            return jnp.hstack([u_final, v_final, p_final])
        else:
            return raw_blended_pred
    return ansatz

# Change this to take args and if fbpinn is set to True, then use xyPINN for the experiment
def create_train_state(key, network_layers, activation, rect: Rect,
                       rard_steps, adam_m_tx, adam_w_tx, is_fbpinn, overlap,
                       n_dom, n_in, n_out, n_w1, n_w2, n_obst,
                       n_new_dom, n_new_in, n_new_out, n_new_w1, n_new_w2) -> TrainState:
    model = JaxPINN(network_layers, nnx.Rngs(42), activation=activation)
    weights = LossWeights(xpinn_weights=(not is_fbpinn))

    keys = jax.random.split(key, 5)

    if is_fbpinn:
        e_xmin, e_xmax, e_ymin, e_ymax = get_extended_bounds(rect, overlap)
    else:
        e_xmin, e_xmax, e_ymin, e_ymax = rect.x_min, rect.x_max, rect.y_min, rect.y_max

    xy_dom = generate_domain_points(keys[0], n_dom, x_min=e_xmin, x_max=e_xmax, y_min=e_ymin, y_max=e_ymax)
    active_dom = n_dom
    max_dom = n_dom + (rard_steps * n_new_dom)
    pad_dom = jnp.zeros((max_dom, 2), dtype=jnp.float32).at[:n_dom].set(xy_dom)

    max_in = n_in + (rard_steps * n_new_in)
    max_out = n_out + (rard_steps * n_new_out)
    max_w1 = n_w1 + (rard_steps * n_new_w1)
    max_w2 = n_w2 + (rard_steps * n_new_w2)

    if jnp.isclose(rect.x_min, 0.0):
        inlet_data = generate_inlet_points(n_in, random_key=keys[1], y_min=e_ymin, y_max=e_ymax)
        active_in = n_in
        pad_in = jnp.zeros((max_in, 2), dtype=jnp.float32).at[:n_in].set(inlet_data)
    else:
        active_in = 0
        pad_in = jnp.zeros((0, 2), dtype=jnp.float32)

    if jnp.isclose(rect.x_max, 1.0):
        outlet_data = generate_outlet_points(n_out, random_key=keys[2], y_min=e_ymin, y_max=e_ymax)
        active_out = n_out
        pad_out = jnp.zeros((max_out, 2), dtype=jnp.float32).at[:n_out].set(outlet_data)
    else:
        active_out = 0
        pad_out = jnp.zeros((0, 2), dtype=jnp.float32)

    if jnp.isclose(rect.y_min, 0.0):
        w1_data = generate_wall_points(keys[3], n_w1, 0.0, x_min=e_xmin, x_max=e_xmax)
        active_w1 = n_w1
        pad_w1 = jnp.zeros((max_w1, 2), dtype=jnp.float32).at[:n_w1].set(w1_data)
    else:
        active_w1 = 0
        pad_w1 = jnp.zeros((0, 2), dtype=jnp.float32)
        
    if jnp.isclose(rect.y_max, 1.0):
        w2_data = generate_wall_points(keys[4], n_w2, 1.0, x_min=e_xmin, x_max=e_xmax)
        active_w2 = n_w2
        pad_w2 = jnp.zeros((max_w2, 2), dtype=jnp.float32).at[:n_w2].set(w2_data)
    else:
        active_w2 = 0
        pad_w2 = jnp.zeros((0, 2), dtype=jnp.float32)

    obst_data = generate_obstacle_points(n_obst, x_min=e_xmin, x_max=e_xmax, y_min=e_ymin, y_max=e_ymax)
   
    data = DomainData(
        xy_pad=pad_dom, active_dom=jnp.array(active_dom, dtype=jnp.int32),
        in_pad=pad_in, active_in=jnp.array(active_in, dtype=jnp.int32),
        out_pad=pad_out, active_out=jnp.array(active_out, dtype=jnp.int32),
        w1_pad=pad_w1, active_w1=jnp.array(active_w1, dtype=jnp.int32),
        w2_pad=pad_w2, active_w2=jnp.array(active_w2, dtype=jnp.int32),
        obst_data=obst_data 
    )

    adam_m = nnx.Optimizer(model, adam_m_tx)
    adam_w = nnx.Optimizer(weights, adam_w_tx)

    graphdef, nnx_state = nnx.split((model, weights, adam_m, adam_w))

    return TrainState(id=rect.id, graphdef=graphdef, nnx_state=nnx_state, 
                      data=data, loss_history=jnp.ones(100, dtype=jnp.float32))

def find_and_create_interfaces(rects, n_interface, tol=1e-5) -> list[InterfacePair]:
    interfaces = []
    
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            rect_A = rects[i]
            rect_B = rects[j]
            
            is_A_left_of_B = np.isclose(rect_A.x_max, rect_B.x_min, atol=tol)
            is_B_left_of_A = np.isclose(rect_B.x_max, rect_A.x_min, atol=tol)
            
            if is_A_left_of_B or is_B_left_of_A:
                y_overlap_min = max(rect_A.y_min, rect_B.y_min)
                y_overlap_max = min(rect_A.y_max, rect_B.y_max)
                
                if y_overlap_max > y_overlap_min: # Yes, they physically touch!
                    x_val = rect_A.x_max if is_A_left_of_B else rect_B.x_max
                    
                    y_points = jnp.linspace(y_overlap_min, y_overlap_max, n_interface)
                    x_points = jnp.full_like(y_points, x_val)
                    xy_int = jnp.hstack([x_points[:, None], y_points[:, None]])
                    
                    interfaces.append(InterfacePair(id_A=rect_A.id, id_B=rect_B.id, points=xy_int))

            is_A_below_B = np.isclose(rect_A.y_max, rect_B.y_min, atol=tol)
            is_B_below_A = np.isclose(rect_B.y_max, rect_A.y_min, atol=tol)
            
            if is_A_below_B or is_B_below_A:
                x_overlap_min = max(rect_A.x_min, rect_B.x_min)
                x_overlap_max = min(rect_A.x_max, rect_B.x_max)
                
                if x_overlap_max > x_overlap_min: # Yes, they physically touch!
                    y_val = rect_A.y_max if is_A_below_B else rect_B.y_max
                    
                    x_points = jnp.linspace(x_overlap_min, x_overlap_max, n_interface)
                    y_points = jnp.full_like(x_points, y_val)
                    xy_int = jnp.hstack([x_points[:, None], y_points[:, None]])
                    
                    interfaces.append(InterfacePair(id_A=rect_A.id, id_B=rect_B.id, points=xy_int))

    return interfaces

def get_ns_residuals(model, points, batch_derivatives_fn, Re, use_fast_math):
    u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = batch_derivatives_fn(model, points, use_fast_math)
    
    c3 = jnp.array(1.0 / 3.0, dtype=jnp.float32)
    c9 = jnp.array(1.0 / 9.0, dtype=jnp.float32)
    c5_Re = jnp.array(1.0 / (5.0 * Re), dtype=jnp.float32)

    nav_x_res = (c3 * u * u_x + v * u_y) + c3 * p_x - (c9 * u_xx + u_yy) * c5_Re
    nav_y_res = (c3 * u * v_x + v * v_y) + p_y - (c9 * v_xx + v_yy) * c5_Re
    cont_res = c3 * u_x + v_y
    
    return nav_x_res, nav_y_res, cont_res

def compute_base_total_loss(model, weights: LossWeights, data: DomainData, 
                            batch_derivatives_fn, Re, use_fast_math, epoch, warmup=0, xy=False):
    # PDE loss
    nav_x_res, nav_y_res, cont_res = get_ns_residuals(model, data.xy_pad, batch_derivatives_fn, Re, use_fast_math)

    pde_mult = jnp.where(epoch < warmup, 0.0, 1.0)
    # pde_mult = jnp.clip((epoch - warmup) / 5000.0, 0.0, 1.0)

    mask_dom = (jnp.arange(data.xy_pad.shape[0]) < data.active_dom)[:, None].astype(jnp.float32)
    mask_dom_flat = mask_dom.flatten()
    nav_x_loss = pde_mult * (jnp.sum(jnp.square(nav_x_res.flatten()) * mask_dom_flat) / jnp.sum(mask_dom_flat))
    nav_y_loss = pde_mult * (jnp.sum(jnp.square(nav_y_res.flatten()) * mask_dom_flat) / jnp.sum(mask_dom_flat))
    cont_loss = pde_mult * (jnp.sum(jnp.square(cont_res.flatten()) * mask_dom_flat) / jnp.sum(mask_dom_flat))

    bc_domain = jnp.vstack([
        data.in_pad, data.out_pad, data.w1_pad, data.w2_pad, data.obst_data
    ])
    pred_mega = model(bc_domain, use_fast_math=use_fast_math)
    
    idx1 = data.in_pad.shape[0]
    idx2 = idx1 + data.out_pad.shape[0]
    idx3 = idx2 + data.w1_pad.shape[0]
    idx4 = idx3 + data.w2_pad.shape[0]

    if data.in_pad.shape[0] > 0 and not xy:
        mask_in = (jnp.arange(data.in_pad.shape[0]) < data.active_in)[:, None].astype(jnp.float32)
        u_inlet_pred = pred_mega[:idx1, 0:1]
        v_inlet_pred = pred_mega[:idx1, 1:2]
        inlet_target = 6 * (data.in_pad[:, 1:2] - jnp.square(data.in_pad[:, 1:2]))
        inlet_res = jnp.square(u_inlet_pred - inlet_target) + jnp.square(v_inlet_pred)
        inlet_loss = jnp.sum(inlet_res * mask_in) / jnp.sum(mask_in)
    else:
        inlet_loss = 0.0

    if data.out_pad.shape[0] > 0 and not xy:
        mask_out = (jnp.arange(data.out_pad.shape[0]) < data.active_out)[:, None].astype(jnp.float32)
        p_outlet_pred = pred_mega[idx1:idx2, 2:3]
        outlet_loss = jnp.sum(jnp.square(p_outlet_pred) * mask_out) / jnp.sum(mask_out)
    else:
        outlet_loss = 0.0

    if data.w1_pad.shape[0] > 0 and not xy:
        mask_w1 = (jnp.arange(data.w1_pad.shape[0]) < data.active_w1)[:, None].astype(jnp.float32)
        u_w1_pred = pred_mega[idx2:idx3, 0:1]
        v_w1_pred = pred_mega[idx2:idx3, 1:2]
        w1_loss = jnp.sum((jnp.square(u_w1_pred) + jnp.square(v_w1_pred)) * mask_w1) / jnp.sum(mask_w1)
    else:
        w1_loss = 0.0

    if data.w2_pad.shape[0] > 0 and not xy:
        mask_w2 = (jnp.arange(data.w2_pad.shape[0]) < data.active_w2)[:, None].astype(jnp.float32)
        u_w2_pred = pred_mega[idx3:idx4, 0:1]
        v_w2_pred = pred_mega[idx3:idx4, 1:2]
        w2_loss = jnp.sum((jnp.square(u_w2_pred) + jnp.square(v_w2_pred)) * mask_w2) / jnp.sum(mask_w2)
    else:
        w2_loss = 0.0

    if data.obst_data.shape[0] > 0:
        u_obst_pred = pred_mega[idx4:, 0:1]
        v_obst_pred = pred_mega[idx4:, 1:2]
        obst_loss = jnp.mean(jnp.square(v_obst_pred) + jnp.square(u_obst_pred))
    else:
        obst_loss = 0.0    

    weighted_loss = (
        weights.navierx.value * nav_x_loss + weights.naviery.value * nav_y_loss + weights.cont.value * cont_loss +
        weights.inlet.value * inlet_loss + weights.outlet.value * outlet_loss + weights.wall1.value * w1_loss +
        weights.wall2.value * w2_loss + weights.obst.value * obst_loss
    )
    
    non_weighted_loss = nav_x_loss + nav_y_loss + cont_loss + inlet_loss + outlet_loss + w1_loss + w2_loss + obst_loss

    return weighted_loss, non_weighted_loss

def xpinn_rect_rard_sampling(rect: Rect, key, model, batch_derivatives_fn, Re, use_fast_math,
                             num_dom=1500, num_in=10, num_out=10, num_w1=7, num_w2=7, k=2.0, 
                             cand_dom_size=5000, cand_bc_size=500, is_fbpinn=False, overlap=0.2):
    
    keys = jax.random.split(key, 10)

    if is_fbpinn:
        e_xmin, e_xmax, e_ymin, e_ymax = get_extended_bounds(rect, overlap)
    else:
        e_xmin, e_xmax, e_ymin, e_ymax = rect.x_min, rect.x_max, rect.y_min, rect.y_max

    cand_dom = generate_domain_points(keys[0], cand_dom_size, x_min=e_xmin, x_max=e_xmax, y_min=e_ymin, y_max=e_ymax)
    ns_res = get_ns_residuals(model, cand_dom, batch_derivatives_fn, Re, use_fast_math)    
    res_dom = jnp.abs(ns_res[0]) + jnp.abs(ns_res[1]) + jnp.abs(ns_res[2])
    
    idx_dom = compute_probs_and_sample(keys[1], res_dom, num_dom, k)
    new_dom = cand_dom[idx_dom]

    if rect.includes_inlet():
        cand_in = generate_inlet_points(cand_bc_size, random_key=keys[2], y_min=e_ymin, y_max=e_ymax)
        pred_in = model(cand_in, use_fast_math=use_fast_math)
        
        target_u = 6.0 * (cand_in[:, 1:2] - jnp.square(cand_in[:, 1:2]))
        res_in = jnp.abs(pred_in[:, 0:1] - target_u) + jnp.abs(pred_in[:, 1:2])
        
        idx_in = compute_probs_and_sample(keys[3], res_in, num_in, k)
        new_in = cand_in[idx_in]
    else:
        new_in = jnp.empty((0, 2), dtype=jnp.float32)

    if rect.includes_outlet():
        cand_out = generate_outlet_points(cand_bc_size, random_key=keys[4], y_min=e_ymin, y_max=e_ymax)
        pred_out = model(cand_out, use_fast_math=use_fast_math)
        
        res_out = jnp.abs(pred_out[:, 2:3])
        
        idx_out = compute_probs_and_sample(keys[5], res_out, num_out, k)
        new_out = cand_out[idx_out]
    else:
        new_out = jnp.empty((0, 2), dtype=jnp.float32)

    if rect.includes_wall1():
        cand_w1 = generate_wall_points(keys[6], cand_bc_size, 0.0, x_min=e_xmin, x_max=e_xmax)
        pred_w1 = model(cand_w1, use_fast_math=use_fast_math)
        
        res_w1 = jnp.abs(pred_w1[:, 0:1]) + jnp.abs(pred_w1[:, 1:2])
        
        idx_w1 = compute_probs_and_sample(keys[7], res_w1, num_w1, k)
        new_w1 = cand_w1[idx_w1]
    else:
        new_w1 = jnp.empty((0, 2), dtype=jnp.float32)

    if rect.includes_wall2():
        cand_w2 = generate_wall_points(keys[8], cand_bc_size, 1.0, x_min=e_xmin, x_max=e_xmax)
        pred_w2 = model(cand_w2, use_fast_math=use_fast_math)
        
        res_w2 = jnp.abs(pred_w2[:, 0:1]) + jnp.abs(pred_w2[:, 1:2])
        
        idx_w2 = compute_probs_and_sample(keys[9], res_w2, num_w2, k)
        new_w2 = cand_w2[idx_w2]
    else:
        new_w2 = jnp.empty((0, 2), dtype=jnp.float32)

    return new_dom, new_in, new_out, new_w1, new_w2

def fbpinn_train_step_decoupled(graphdefs_dict, states_dict, weights_dict, adams_dict, data_dict, rects_dict,
                                batch_derivatives_fn, Re, epoch, warmup, overlap, 
                                use_fast_math=False, xy=False):
    total_w_loss = 0.0
    total_nw_loss = 0.0
    w_loss_dict = {}
    nw_loss_dict = {}
    grads_weights_dict = {}

    fbpinn_ansatz = create_fbpinn_ansatz(graphdefs_dict, rects_dict, overlap, xy)
    
    for active_sid, active_data in data_dict.items():
        
        def objective(my_m_state, my_weights):
            # Create a temporary state dictionary with the live tracked state
            temp_states_dict = {**states_dict, active_sid: my_m_state}
            
            # Wrap it in a clean closure for the derivatives function
            def local_fbpinn(eval_pts, use_fast_math=use_fast_math):
                return fbpinn_ansatz(eval_pts, temp_states_dict, active_sid=active_sid, use_fast_math=use_fast_math)
            
            w_loss, nw_loss = compute_base_total_loss(
                local_fbpinn, my_weights, active_data, 
                batch_derivatives_fn, Re, use_fast_math, epoch, warmup, xy
            )
            return w_loss, nw_loss
        
        # Calculate gradients with respect to the State, not the Model
        grad_fn = nnx.value_and_grad(objective, argnums=(0, 1), has_aux=True)
        (w_loss, nw_loss), (grad_m_state, grad_w) = grad_fn(states_dict[active_sid], weights_dict[active_sid])
        
        # Apply the gradient state to the optimizer
        adams_dict[active_sid].update(grad_m_state)
        
        grads_weights_dict[active_sid] = grad_w
        total_w_loss += w_loss
        total_nw_loss += nw_loss
        w_loss_dict[active_sid] = w_loss
        nw_loss_dict[active_sid] = nw_loss
        
    return grads_weights_dict, total_w_loss, total_nw_loss, w_loss_dict, nw_loss_dict

def xpinn_train_step(models_dict, weights_dict, adams_dict, data_dict, interfaces,
                     batch_derivatives_fn, Re, epoch, warmup, use_fast_math=False):
    def objective(live_models, live_weights):
        total_w_loss = 0.0
        total_nw_loss = 0.0
        w_loss_dict = {}
        nw_loss_dict = {}

        for sid, data in data_dict.items():
            w_loss, nw_loss = compute_base_total_loss(
                live_models[sid], live_weights[sid], data, 
                batch_derivatives_fn, Re, use_fast_math, epoch, warmup
            )

            with jax.named_scope(f"interface_loss_{sid}"):
                for inter in interfaces:
                    if inter.id_A == sid or inter.id_B == sid:
                        other_id = inter.id_B if inter.id_A == sid else inter.id_A
                        
                        my_pred = live_models[sid](inter.points, use_fast_math=use_fast_math)
                        my_ns = get_ns_residuals(live_models[sid], inter.points, batch_derivatives_fn, Re, use_fast_math)

                        other_pred = jax.lax.stop_gradient(live_models[other_id](inter.points, use_fast_math=use_fast_math))
                        other_ns = jax.lax.stop_gradient(get_ns_residuals(live_models[other_id], inter.points, batch_derivatives_fn, Re, use_fast_math))

                        diff_x = my_ns[0] - other_ns[0]
                        diff_y = my_ns[1] - other_ns[1]
                        diff_cont = my_ns[2] - other_ns[2]
                        loss_int_r = jnp.mean(jnp.square(diff_x) + jnp.square(diff_y) + jnp.square(diff_cont))
                        
                        diff_avg = my_pred - (my_pred + other_pred) / jnp.array(2.0, dtype=jnp.float32)
                        loss_int_avg = jnp.mean(jnp.square(diff_avg))

                        w_loss += live_weights[sid].int_res.value * loss_int_r + live_weights[sid].int_avg.value * loss_int_avg
                        nw_loss += loss_int_r + loss_int_avg
            
            total_w_loss += w_loss
            total_nw_loss += nw_loss
            w_loss_dict[sid] = w_loss
            nw_loss_dict[sid] = nw_loss

        # tuple is the auxilary return (that's why has_aux=True below)
        return total_w_loss, (total_nw_loss, w_loss_dict, nw_loss_dict) 

    grad_fn = nnx.value_and_grad(objective, argnums=(0, 1), has_aux=True)
    (w_loss, (nw_loss, w_loss_dict, nw_loss_dict)), (grads_models, grads_weights) = grad_fn(models_dict, weights_dict)

    for sid in models_dict.keys():
        adams_dict[sid].update(grads_models[sid])
        
    return grads_weights, w_loss, nw_loss, w_loss_dict, nw_loss_dict

def build_monolithic_adam(interfaces, domain_rects_dict, batch_derivatives_fn, 
                          Re, num_new_dom, num_new_in, num_new_out, num_new_w1, num_new_w2, 
                          is_fbpinn, overlap,
                          rard_freq=2000, dw_freq=500, warmup=2000, max_rard=10000, max_dw=40000, xy=False):

    def dynamic_weighting(epoch, loss_history, weights, adam_weights, w_grads):
            w_cond = jnp.logical_and(
                epoch % dw_freq == 0,
                jnp.logical_and(
                    jnp.logical_and(epoch > warmup, epoch < max_dw),
                    jnp.logical_and(
                        loss_history[-1] < loss_history[-2],
                        jnp.logical_and(
                            loss_history[-2] < loss_history[-3],
                            loss_history[-1] < loss_history[-10]
                        )
                    )
                )
            )

            w_gdef, w_state = nnx.split(weights)
            aw_gdef, aw_state = nnx.split(adam_weights)

            def apply_weight_update(args):
                ws, aws, grads = args
                w, aw = nnx.merge(w_gdef, ws), nnx.merge(aw_gdef, aws)
                
                negative_grads = jax.tree.map(lambda g: -g, grads)
                aw.update(negative_grads)
                
                curr_w_state = nnx.state(w, nnx.Param)
                pos_w_state = jax.tree.map(lambda x: jnp.maximum(x, 1e-4), curr_w_state)
                nnx.update(w, pos_w_state)

                _, new_ws = nnx.split(w)
                _, new_aws = nnx.split(aw)
                return new_ws, new_aws
            
            def skip_weight_update(args):
                ws, aws, _ = args
                return ws, aws
            
            new_w_state, new_aw_state = jax.lax.cond(
                w_cond, apply_weight_update, skip_weight_update, (w_state, aw_state, w_grads)
            )
            nnx.update(weights, new_w_state)
            nnx.update(adam_weights, new_aw_state)

    def rard_update(state_tuple, rect, model_callable, sid, epoch):
        (xy_dom, active_dom, in_pad, active_in, out_pad, active_out, 
         w1_pad, active_w1, w2_pad, active_w2, k) = state_tuple
        
        k, rard_key = jax.random.split(k)
        jax.debug.print("[Subdomain {id}]-----> RAR-D epoch: {e}", id=sid, e=epoch)

        new_dom, new_in, new_out, new_w1, new_w2 = xpinn_rect_rard_sampling(
            rect, rard_key, model_callable, batch_derivatives_fn, Re, False,
            num_dom=num_new_dom, num_in=num_new_in, num_out=num_new_out, 
            num_w1=num_new_w1, num_w2=num_new_w2, is_fbpinn=is_fbpinn, overlap=overlap
        )
        
        xy_dom = jax.lax.dynamic_update_slice(xy_dom, new_dom, (active_dom, 0))
        active_dom += num_new_dom
        
        if new_in.shape[0] > 0:
            in_pad = jax.lax.dynamic_update_slice(in_pad, new_in, (active_in, 0))
            active_in += num_new_in
        if new_out.shape[0] > 0:
            out_pad = jax.lax.dynamic_update_slice(out_pad, new_out, (active_out, 0))
            active_out += num_new_out
        if new_w1.shape[0] > 0:
            w1_pad = jax.lax.dynamic_update_slice(w1_pad, new_w1, (active_w1, 0))
            active_w1 += num_new_w1
        if new_w2.shape[0] > 0:
            w2_pad = jax.lax.dynamic_update_slice(w2_pad, new_w2, (active_w2, 0))
            active_w2 += num_new_w2

        return (xy_dom, active_dom, in_pad, active_in, out_pad, active_out, w1_pad, active_w1, w2_pad, active_w2, k)

    def xpinn_adam(epochs, init_state):
        def body_loop(epoch, state):
            train_states, key = state

            models_dict, weights_dict, adams_m_dict, adams_w_dict, data_dict = {}, {}, {}, {}, {}
            for sid, ts in train_states.items():
                m, w, am, aw = nnx.merge(ts.graphdef, ts.nnx_state)
                models_dict[sid] = m
                weights_dict[sid] = w
                adams_m_dict[sid] = am
                adams_w_dict[sid] = aw
                data_dict[sid] = ts.data

            grads_weights, w_loss, nw_loss, w_loss_dict, nw_loss_dict = xpinn_train_step(
                models_dict, weights_dict, adams_m_dict, data_dict, interfaces,
                batch_derivatives_fn, Re, epoch, warmup, use_fast_math=False
            )

            updated_states = {}
            for sid, ts in train_states.items():
                m, w, am, aw = models_dict[sid], weights_dict[sid], adams_m_dict[sid], adams_w_dict[sid]
                
                new_history = jnp.roll(ts.loss_history, -1).at[-1].set(w_loss_dict[sid])
                dynamic_weighting(epoch, new_history, w, aw, grads_weights[sid])

                rard_cond = jnp.logical_and(epoch % rard_freq == 0, jnp.logical_and(epoch > warmup, epoch < max_rard))
                
                def apply_rard(args): return rard_update(args, domain_rects_dict[sid], m, sid, epoch)

                def skip_rard(args): return args

                state_tuple = (ts.data.xy_pad, ts.data.active_dom, ts.data.in_pad, ts.data.active_in, 
                            ts.data.out_pad, ts.data.active_out, ts.data.w1_pad, ts.data.active_w1, 
                            ts.data.w2_pad, ts.data.active_w2, key)
                out = jax.lax.cond(rard_cond, apply_rard, skip_rard, state_tuple)
                
                new_data = ts.data.replace(
                    xy_pad=out[0], active_dom=out[1], in_pad=out[2], active_in=out[3],
                    out_pad=out[4], active_out=out[5], w1_pad=out[6], active_w1=out[7],
                    w2_pad=out[8], active_w2=out[9]
                )
                key = out[-1]

                _, new_nnx_state = nnx.split((m, w, am, aw))
                updated_states[sid] = ts.replace(nnx_state=new_nnx_state, data=new_data, loss_history=new_history)

            jax.lax.cond(
                epoch % 500 == 0, 
                lambda op: jax.debug.print("Epoch {e:05d} | Global NW Loss: {nw:.4f} | Global W Loss: {w:.4f}", e=op[0], nw=op[1], w=op[2]), 
                lambda _: None, operand=(epoch, nw_loss, w_loss)
            )

            return (updated_states, key)

        return jax.lax.fori_loop(0, epochs, body_loop, init_state)
    
    def fbpinn_adam(epochs, init_state):
        def body_loop(epoch, state):
            train_states, key = state

            models_dict = {}
            graphdefs_dict, states_dict = {}, {}
            weights_dict, adams_m_dict, adams_w_dict, data_dict = {}, {}, {}, {}
            
            for sid, ts in train_states.items():
                m, w, am, aw = nnx.merge(ts.graphdef, ts.nnx_state)
                models_dict[sid] = m
                
                # Split model to get pure JAX states
                g, s = nnx.split(m)
                graphdefs_dict[sid] = g
                states_dict[sid] = s
                
                weights_dict[sid] = w
                adams_m_dict[sid] = am
                adams_w_dict[sid] = aw
                data_dict[sid] = ts.data

            grads_weights, w_loss, nw_loss, w_loss_dict, _ = fbpinn_train_step_decoupled(
                graphdefs_dict, states_dict, weights_dict, adams_m_dict, data_dict, domain_rects_dict,
                batch_derivatives_fn, Re, epoch, warmup, overlap, use_fast_math=False
            )

            # Build global callable for RAR-D evaluation using UPDATED states
            fbpinn_ansatz = create_fbpinn_ansatz(graphdefs_dict, domain_rects_dict, overlap, xy)
            current_states_dict = {sid: nnx.state(models_dict[sid]) for sid in train_states.keys()}
            
            def global_fbpinn_eval(eval_pts, use_fast_math=False):
                return fbpinn_ansatz(eval_pts, current_states_dict, active_sid=None, use_fast_math=use_fast_math)

            updated_states = {}
            for sid, ts in train_states.items():
                m, w, am, aw = models_dict[sid], weights_dict[sid], adams_m_dict[sid], adams_w_dict[sid]
                
                new_history = jnp.roll(ts.loss_history, -1).at[-1].set(w_loss_dict[sid])
                dynamic_weighting(epoch, new_history, w, aw, grads_weights[sid])

                rard_cond = jnp.logical_and(epoch % rard_freq == 0, jnp.logical_and(epoch > warmup, epoch < max_rard))
                
                def apply_rard(args): return rard_update(args, domain_rects_dict[sid], global_fbpinn_eval, sid, epoch)

                def skip_rard(args): return args

                state_tuple = (ts.data.xy_pad, ts.data.active_dom, ts.data.in_pad, ts.data.active_in, 
                            ts.data.out_pad, ts.data.active_out, ts.data.w1_pad, ts.data.active_w1, 
                            ts.data.w2_pad, ts.data.active_w2, key)
                out = jax.lax.cond(rard_cond, apply_rard, skip_rard, state_tuple)
                
                new_data = ts.data.replace(
                    xy_pad=out[0], active_dom=out[1], in_pad=out[2], active_in=out[3],
                    out_pad=out[4], active_out=out[5], w1_pad=out[6], active_w1=out[7],
                    w2_pad=out[8], active_w2=out[9]
                )
                key = out[-1]

                _, new_nnx_state = nnx.split((m, w, am, aw))
                updated_states[sid] = ts.replace(nnx_state=new_nnx_state, data=new_data, loss_history=new_history)

            jax.lax.cond(
                epoch % 500 == 0, 
                lambda op: jax.debug.print("Epoch {e:05d} | Global NW Loss: {nw:.4f} | Global W Loss: {w:.4f}", e=op[0], nw=op[1], w=op[2]), 
                lambda _: None, operand=(epoch, nw_loss, w_loss)
            )

            return (updated_states, key)

        return jax.lax.fori_loop(0, epochs, body_loop, init_state)

    return jax.jit(fbpinn_adam) if is_fbpinn else jax.jit(xpinn_adam)

def save_adam_data(ts: TrainState, name, subdomain_id, checkpointer, save_dir):
    output_name = f"{name}_{subdomain_id}_adam"
    print(f"Saving model state with name '{output_name}'...")
    model, weights, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
    _, state = nnx.split(model)
    checkpointer.save(os.path.join(save_dir, output_name), state)
    checkpointer.wait_until_finished()
    print(f"[Subdomain {subdomain_id}] Model state saved!")
    data = ts.data
    to_save = {
        "xy_domain_padded": np.array(data.xy_pad),
        "active_dom": np.array(data.active_dom),
        "inlet_padded": np.array(data.in_pad),
        "active_in": np.array(data.active_in),
        "outlet_padded": np.array(data.out_pad),
        "active_out": np.array(data.active_out),
        "wall1_padded": np.array(data.w1_pad),
        "active_w1": np.array(data.active_w1),
        "wall2_padded": np.array(data.w2_pad),
        "active_w2": np.array(data.active_w2),
        "obst_wall_data": np.array(data.obst_data),
        "w_navierx": np.array(weights.navierx.value),
        "w_naviery": np.array(weights.naviery.value),
        "w_cont": np.array(weights.cont.value),
        "w_inlet": np.array(weights.inlet.value),
        "w_outlet": np.array(weights.outlet.value),
        "w_wall1": np.array(weights.wall1.value),
        "w_wall2": np.array(weights.wall2.value),
        "w_obst": np.array(weights.obst.value),
        "loss_history": np.array(ts.loss_history)
    }

    if weights.xpinn_weights:
        to_save["int_res"] = np.array(weights.int_res.value)
        to_save["int_avg"] = np.array(weights.int_avg.value)

    np.savez(f"{save_dir}/data.npz", **to_save)
    print("Data saved!")

    print(f"\n--- Final Adam Loss Weights ({subdomain_id}) ---")
    print(f"  Navier X:   {weights.navierx.value:.4f}")
    print(f"  Navier Y:   {weights.naviery.value:.4f}")
    print(f"  Continuity: {weights.cont.value:.4f}")
    print(f"  Inlet:      {weights.inlet.value:.4f}")
    print(f"  Outlet:     {weights.outlet.value:.4f}")
    print(f"  Wall 1:     {weights.wall1.value:.4f}")
    print(f"  Wall 2:     {weights.wall2.value:.4f}")
    print(f"  Obstacle:   {weights.obst.value:.4f}")
    if weights.xpinn_weights:
        print(f"  IntRes:     {weights.int_res.value:.4f}")
        print(f"  IntAvg:     {weights.int_avg.value:.4f}")
    print("-------------------------------\n")

def evaluate_points(model_callable, dom_data, in_data, out_data, w1_data, w2_data, obst_data, batch_derivatives_fn, Re):
    """Evaluates MSE losses for a given callable (local model or global FBPINN ansatz)."""
    nav_x_res, nav_y_res, cont_res = get_ns_residuals(model_callable, dom_data, batch_derivatives_fn, Re, False)

    metrics = {
        "navx": jnp.mean(jnp.square(nav_x_res)).item() if dom_data.shape[0] > 0 else 0.0,
        "navy": jnp.mean(jnp.square(nav_y_res)).item() if dom_data.shape[0] > 0 else 0.0,
        "cont": jnp.mean(jnp.square(cont_res)).item() if dom_data.shape[0] > 0 else 0.0,
    }
    metrics["pde"] = metrics["navx"] + metrics["navy"] + metrics["cont"]

    def mse_loss(pts, target_fn=None):
        if pts.shape[0] == 0: return 0.0
        pred = model_callable(pts, False)
        if target_fn:
            res = jnp.square(pred[:, 0:1] - target_fn(pts)) + jnp.square(pred[:, 1:2])
        else:
            res = jnp.square(pred[:, 2:3]) if target_fn is False else jnp.square(pred[:, 0:1]) + jnp.square(pred[:, 1:2])
        return jnp.mean(res).item()

    metrics["inlet"] = mse_loss(in_data, lambda p: 6.0 * (p[:, 1:2] - jnp.square(p[:, 1:2])))
    metrics["outlet"] = mse_loss(out_data, False)
    metrics["wall1"] = mse_loss(w1_data)
    metrics["wall2"] = mse_loss(w2_data)
    metrics["obst"] = mse_loss(obst_data)
    
    metrics["total"] = sum(metrics.values()) - metrics["pde"] # pde is already the sum of navx, navy, cont
    return metrics

def evaluate_interface_losses(mA, mB, interface_points, batch_derivatives_fn, Re):
    predA = mA(interface_points, False)
    nsA = get_ns_residuals(mA, interface_points, batch_derivatives_fn, Re, False)

    predB = mB(interface_points, False)
    nsB = get_ns_residuals(mB, interface_points, batch_derivatives_fn, Re, False)

    loss_int_avg = jnp.mean(jnp.square(predA - (predA + predB) / 2.0)).item()
    loss_int_res = jnp.mean(sum(jnp.square(a - b) for a, b in zip(nsA, nsB))).item()
    return loss_int_avg, loss_int_res

def evaluate_comsol_l2(predict_fn, Re=10, rho=1.23, mu=1.78e-5, csv_dir="/home/users/nspyrop/flow_pinn/acc_analysis/data/raw"):
    """Generic COMSOL evaluator that accepts any batched prediction function."""
    H, L, R = 1.0, 3.0, 0.1
    Umean = (mu * Re) / (2 * rho * R)
    csv_path = os.path.join(csv_dir, f"comsol_solution_Re_{Re}.csv")
    
    if not os.path.exists(csv_path):
        print(f"\n[Warning] COMSOL data not found at {csv_path}. Skipping L2 Evaluation.")
        return

    df = pd.read_csv(csv_path).dropna(subset=['x', 'y', 'U', 'p'])
    x_star, y_star = df['x'].values / L, df['y'].values / H
    true_vel_mag = df['U'].values / Umean
    true_p = df['p'].values / (rho * Umean**2)
    pts_global = np.column_stack([x_star, y_star])

    print("\nEvaluating Model against COMSOL ground truth...")
    N = pts_global.shape[0]
    pred_vel_mag, pred_p = np.zeros(N), np.zeros(N)

    # Batch evaluation to prevent OOM
    for i in range(0, N, 10000):
        pts_batch = pts_global[i:i+10000]
        pred_batch = predict_fn(pts_batch) # predict_fn expects and returns numpy arrays
        
        pred_vel_mag[i:i+10000] = np.sqrt(pred_batch[:, 0]**2 + pred_batch[:, 1]**2)
        pred_p[i:i+10000] = pred_batch[:, 2]

    error_vel = np.linalg.norm(pred_vel_mag - true_vel_mag) / np.linalg.norm(true_vel_mag)
    error_p = np.linalg.norm(pred_p - true_p) / np.linalg.norm(true_p)

    print("="*50)
    print(f"Relative L2 Error in Velocity Magnitude: {error_vel * 100:.3f}%")
    print(f"Relative L2 Error in Pressure:           {error_p * 100:.3f}%")
    print("="*50)

def evaluate_universal_architecture(models, rects, interfaces, sds, ds_path, 
                                    batch_derivatives_fn, Re, is_fbpinn, overlap, xy):
    domain_rects_dict = {r.id: r for r in rects}

    if not is_fbpinn:
        print("\n" + "="*50 + "\nXPINN: INDIVIDUAL SUBDOMAIN METRICS\n" + "="*50)
        
        # Dictionaries to accumulate Sum of Squared Errors (SSE) and point counts
        global_sse = {k: 0.0 for k in ["navx", "navy", "cont", "pde", "inlet", "outlet", "wall1", "wall2", "obst"]}
        global_counts = {k: 0 for k in global_sse.keys()}
        
        for i in range(sds):
            data = np.load(f"{ds_path}_{i}.npz")
            
            # Map metrics to their respective point counts for correct weighting
            pt_counts = {
                "navx": data["dom_data"].shape[0], "navy": data["dom_data"].shape[0], 
                "cont": data["dom_data"].shape[0], "pde": data["dom_data"].shape[0],
                "inlet": data["in_data"].shape[0], "outlet": data["out_data"].shape[0],
                "wall1": data["w1_data"].shape[0], "wall2": data["w2_data"].shape[0],
                "obst": data["obst_data"].shape[0]
            }

            metrics = evaluate_points(models[i], jnp.array(data["dom_data"]), jnp.array(data["in_data"]), 
                                      jnp.array(data["out_data"]), jnp.array(data["w1_data"]), 
                                      jnp.array(data["w2_data"]), jnp.array(data["obst_data"]), batch_derivatives_fn, Re)
            print(f"--- Subdomain {i} ---")
            for k, v in metrics.items(): 
                print(f"  {k:<10} {v:.6e}")
                if k != "total":
                    global_sse[k] += v * pt_counts[k]  # Accumulate sum of squared errors
                    global_counts[k] += pt_counts[k]   # Accumulate point count

        print("\n" + "="*50 + "\nXPINN: GLOBAL AGGREGATED METRICS\n" + "="*50)
        final_global_metrics = {}
        for k in global_sse.keys():
            final_global_metrics[k] = global_sse[k] / global_counts[k] if global_counts[k] > 0 else 0.0
            print(f"Global {k:<10} {final_global_metrics[k]:.6e}")
            
        final_global_total = sum(final_global_metrics.values()) - final_global_metrics["pde"]
        print("-" * 34)
        print(f"GLOBAL TOTAL LOSS: {final_global_total:.6e}")

        print("\n" + "="*50 + "\nXPINN: INTERFACE CONTINUITY METRICS\n" + "="*50)
        avg_int_avg, avg_int_res = 0.0, 0.0
        for inter in interfaces:
            i_avg, i_res = evaluate_interface_losses(models[inter.id_A], models[inter.id_B], inter.points, batch_derivatives_fn, Re)
            avg_int_avg += i_avg
            avg_int_res += i_res
            print(f"Interface [{inter.id_A} <-> {inter.id_B}] Mismatches -> Avg: {i_avg:.6e} | Res: {i_res:.6e}")
        
        num_inter = max(1, len(interfaces))
        print(f"\n---> Global Average Mismatch:  {avg_int_avg / num_inter:.6e}")
        print(f"---> Global Residual Mismatch: {avg_int_res / num_inter:.6e}")

        # XPINN Prediction Wrapper for COMSOL
        def xpinn_predict(pts):
            pred, counts = np.zeros((pts.shape[0], 3)), np.zeros(pts.shape[0])
            for rect in rects:
                mask = (pts[:, 0] >= rect.x_min) & (pts[:, 0] <= rect.x_max) & \
                       (pts[:, 1] >= rect.y_min) & (pts[:, 1] <= rect.y_max)
                if np.any(mask):
                    pred[mask] += np.array(models[rect.id](jnp.array(pts[mask]), False))
                    counts[mask] += 1.0
            return pred / np.maximum(counts, 1.0)[:, None]
        
        evaluate_comsol_l2(xpinn_predict, Re)

    else:
        print("\n" + "="*50 + "\nFBPINN: GLOBAL BLENDED EVALUATION\n" + "="*50)
        
        graphdefs_dict, states_dict = {}, {}
        for sid, m in models.items():
            g, s = nnx.split(m)
            graphdefs_dict[sid], states_dict[sid] = g, s

        fbpinn_ansatz = create_fbpinn_ansatz(graphdefs_dict, domain_rects_dict, overlap, xy)
        global_callable = lambda pts, use_fast_math=False: fbpinn_ansatz(pts, states_dict, active_sid=None, use_fast_math=use_fast_math)

        data = np.load(f"{ds_path}_full.npz")
        metrics = evaluate_points(global_callable, jnp.array(data["dom_data"]), jnp.array(data["in_data"]), 
                                  jnp.array(data["out_data"]), jnp.array(data["w1_data"]), 
                                  jnp.array(data["w2_data"]), jnp.array(data["obst_data"]), batch_derivatives_fn, Re)
        
        for k, v in metrics.items(): print(f"Global {k:<10} {v:.6e}")

        # FBPINN Prediction Wrapper for COMSOL
        fbpinn_predict = lambda pts: np.array(global_callable(jnp.array(pts), use_fast_math=False))
        evaluate_comsol_l2(fbpinn_predict, Re)

    return models

def parse_rects(config_file):
    rects = []
    with open(config_file, "r") as f:
        settings = json.load(f)
    subdomains = settings["subdomains"]
    for i in range(len(subdomains)):
        rect = subdomains[i]
        rects.append(Rect(id=rect["id"], x_min=rect["x_min"], x_max=rect["x_max"], y_min=rect["y_min"], y_max=rect["y_max"]))
    return rects

if __name__ == "__main__":
    print("Checking for JAX GPU availability...")

    if jax.default_backend() != 'gpu':
        sys.exit("ERROR: JAX is running on the CPU! Check your CUDA drivers and JAX installation.")

    gpu_devices = jax.devices('gpu')
    print(f"SUCCESS: JAX is connected to {len(gpu_devices)} GPU(s).")
    for dev in gpu_devices:
        print(f" -> {dev.device_kind}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_steps", type=float, nargs='+', default=[1e-3, 5e-4, 1e-4])
    parser.add_argument("--lr_bounds", type=int, nargs='+', default=[20000, 30000])
    parser.add_argument("--scheduler", type=str, default="original")
    
    parser.add_argument("--tmp_xy", action="store_true")

    for field in fields(Config):
        if field.default == None:
            parser.add_argument(f"--{field.name}", type=field.type, required=True)
        elif isinstance(field.default, bool):
            parser.add_argument(f"--{field.name}", action="store_true")
        else:
            parser.add_argument(f"--{field.name}", type=field.type, default=field.default)

    args = parser.parse_args()

    assert len(args.lr_steps) == len(args.lr_bounds) + 1, "Number of --lr_steps must be exactly one more than --lr_bounds!"

    for arg, value in vars(args).items():
        print(f"{arg:>15} : {value}")

    Re = args.re
    name = args.name
    epochs = args.epochs
    rard_max = args.rard_max + 1
    iters = args.iters
    lbfgs_outer = args.lbfgs_outer

    if args.nsys:
        epochs = 20
        iters = 20
        lbfgs_outer = 2

    master_key = jax.random.PRNGKey(42)

    network_layers = (2, *([args.neurons] * args.layers), 3)

    batch_derivatives_fn = create_derivative_fn()

    sc = args.scheduler
    if sc == "cos":
        print("Using cosine scheduler")
        lr_schedule = optax.join_schedules(
            schedules=[
                optax.constant_schedule(5e-4), # Warm-up phase scheduler
                optax.cosine_decay_schedule( # Second phase scheduler
                    init_value=5e-4, 
                    decay_steps=(args.epochs - args.warmup), 
                    alpha=(1e-5/5e-4)
                )
            ],
            boundaries=[args.warmup]
        )
    elif sc == "steps":
        print("Using steps scheduler")
        schedules = [optax.constant_schedule(lr) for lr in args.lr_steps]
        lr_schedule = optax.join_schedules(
            schedules=schedules,
            boundaries=args.lr_bounds
        )
    else:
        print("Using original scheduler")
        lr_schedule = optax.constant_schedule(1e-3)        

    rard_steps = int(rard_max // args.rard_f)

    common_args = {
        'n_dom': args.n_dom, 'n_in': args.n_inlet, 'n_out': args.n_inlet, 'n_w1': args.n_wall, 'n_w2': args.n_wall, 'n_obst': args.n_obst,
        'n_new_dom': args.n_new_dom, 'n_new_in': args.n_new_in, 'n_new_out': args.n_new_out, 'n_new_w1': args.n_new_w1, 'n_new_w2': args.n_new_w2,
        'is_fbpinn': args.fbpinn, 'overlap': args.overlap
    }

    domain_rects = parse_rects(args.subdomains)
    assert len(domain_rects) > 0, "Cannot find any subdomains!"

    N_sd = len(domain_rects)

    train_keys = jax.random.split(master_key, len(domain_rects))
    train_states: dict[int, TrainState] = {}
    for i, rect in enumerate(domain_rects):
        # Common default optimizers
        adam_m_tx = optax.chain(
            optax.clip_by_global_norm(args.clip_grads),
            optax.adam(learning_rate=lr_schedule)
        )
        adam_w_tx = optax.adam(learning_rate=args.dw_lr)

        train_states[rect.id] = create_train_state(
            train_keys[i], network_layers, args.activation, rect, 
            rard_steps, adam_m_tx, adam_w_tx,
            **common_args
        )

    interfaces = find_and_create_interfaces(domain_rects, args.n_interface)

    # Debug initial state
    for ts in train_states.values():
        ts.debug_python()
    for inter in interfaces:
        inter.debug_python()

    save_dir = f"/home/users/nspyrop/flow_pinn/experiments/{name}"
    initial_state = (train_states, master_key)

    if not args.eval_only:
        print("\n--- Compiling Adam (AOT) ---")

        domain_rects_dict = {r.id: r for r in domain_rects}

        adam_fn = build_monolithic_adam(
            interfaces, domain_rects_dict, batch_derivatives_fn, Re, 
            args.n_new_dom, args.n_new_in, args.n_new_out, args.n_new_w1, args.n_new_w2,
            args.fbpinn, args.overlap,
            max_rard=rard_max, rard_freq=args.rard_f, warmup=args.warmup, dw_freq=args.dw_f, max_dw=args.dw_max, xy=args.tmp_xy
        )
        
        t0_comp_adam = time.time()
        compiled_adam = adam_fn.lower(epochs, initial_state).compile()
        t1_comp_adam = time.time()

        print(f"---> Cost Analysis: {compiled_adam.cost_analysis()}")
        print(f"---> Memory Analysis: {compiled_adam.memory_analysis()}")
        
        adam_compile_time = t1_comp_adam - t0_comp_adam
        print(f"Adam Compilation Time: {adam_compile_time:.2f} seconds")

        print("\n--- Executing Adam ---")    

        if args.nsys:
            with nvtx.annotate("warmup_adam", color="green"):
                warmup_state, _ = compiled_adam(10, initial_state) # warmup run
                jax.block_until_ready(warmup_state)

            print("Warmup finished...")

            t0_exec_adam = time.time()

            with nvtx.annotate(message="actual_adam", color="red"):
                final_state = compiled_adam(epochs, initial_state)
                jax.block_until_ready(final_state)

            t1_exec_adam = time.time()
        else:
            t0_exec_adam = time.time()
            final_state = compiled_adam(epochs, initial_state)
            jax.block_until_ready(final_state) # Force CPU to wait
            t1_exec_adam = time.time()

        adam_exec_time = t1_exec_adam - t0_exec_adam
        print(f"Adam Execution Time: {adam_exec_time:.2f} seconds\n")

        if not args.nsys:
            os.makedirs(save_dir, exist_ok=True)
            checkpointer = ocp.StandardCheckpointer()

        final_states_dict, final_key = final_state
        for sid, ts in final_states_dict.items():
            # Update the train states so they can be used in the next training phase with L-BFGS
            train_states[sid] = ts 
            final_loss = ts.loss_history[-1]
            print(f"Subdomain {sid} | Final Adam Loss: {final_loss:.6f}")

            if not args.nsys: save_adam_data(ts, name, sid, checkpointer, save_dir)

        master_key = final_key

        adam_models = {}
        for sid, ts in train_states.items():
            m, _, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
            adam_models[sid] = m

        print(f"\n=====[ Re = {Re} | {name} ]=====\n")
        print("Adam Models:\n")
        dataset_name = os.path.basename(args.dataset_dir)
        evaluate_universal_architecture(
            adam_models, domain_rects, interfaces, N_sd, 
            f"{args.dataset_dir}/{dataset_name}", 
            batch_derivatives_fn, Re, args.fbpinn, args.overlap, args.tmp_xy
        )

        if not args.adam_only:
            print("\nSwitching to Decoupled L-BFGS...")
            
            sids = sorted(list(train_states.keys()))
            
            m_gdefs = {sid: nnx.split(nnx.merge(train_states[sid].graphdef, train_states[sid].nnx_state)[0])[0] for sid in sids}
            w_gdefs = {sid: nnx.split(nnx.merge(train_states[sid].graphdef, train_states[sid].nnx_state)[1])[0] for sid in sids}
            m_states = {sid: nnx.split(nnx.merge(train_states[sid].graphdef, train_states[sid].nnx_state)[0])[1] for sid in sids}
            w_states = {sid: nnx.split(nnx.merge(train_states[sid].graphdef, train_states[sid].nnx_state)[1])[1] for sid in sids}

            outer_lbfgs_loops = lbfgs_outer
            inner_lbfgs_steps = iters // outer_lbfgs_loops

            print(f"Decoupled LBFGS iterations:")
            print(f"\tTotal Iters = {iters}")
            print(f"\tOuter Loops = {outer_lbfgs_loops}")
            print(f"\tInner Loops = {inner_lbfgs_steps}")

            lbfgs_updates = {}
            
            print("\n--- Compiling Separate L-BFGS Solvers ---")
            t0_comp_lbfgs = time.time()

            for active_sid in sids:
                if args.fbpinn:
                    def build_obj(sid_to_opt):
                        def objective(my_m_state, fixed_args):
                            my_w_state, all_m_states = fixed_args
                            
                            # Merge my active state with the rest of the frozen states
                            temp_states_dict = {**all_m_states, sid_to_opt: my_m_state}
                            my_w = nnx.merge(w_gdefs[sid_to_opt], my_w_state)
                            
                            fbpinn_ansatz = create_fbpinn_ansatz(m_gdefs, domain_rects_dict, args.overlap, args.tmp_xy)
                            def local_fbpinn(eval_pts, use_fast_math=False):
                                return fbpinn_ansatz(eval_pts, temp_states_dict, active_sid=sid_to_opt, use_fast_math=use_fast_math)
                            
                            w_loss, _ = compute_base_total_loss(
                                local_fbpinn, my_w, train_states[sid_to_opt].data, batch_derivatives_fn, Re, False, epochs, args.warmup, args.tmp_xy
                            )
                            return w_loss
                        return objective
                else:
                    def build_obj(sid_to_opt):
                        def objective(my_m_state, fixed_args):
                            my_w_state, all_m_states = fixed_args
                            
                            my_m = nnx.merge(m_gdefs[sid_to_opt], my_m_state)
                            my_w = nnx.merge(w_gdefs[sid_to_opt], my_w_state)
                            
                            # Compute Base PDE/BC Loss
                            w_loss, _ = compute_base_total_loss(
                                my_m, my_w, train_states[sid_to_opt].data, batch_derivatives_fn, Re, False, epochs, args.warmup
                            )

                            # Compute Interface Losses against FROZEN neighbors
                            for i, inter in enumerate(interfaces):
                                if inter.id_A == sid_to_opt or inter.id_B == sid_to_opt:
                                    other_id = inter.id_B if inter.id_A == sid_to_opt else inter.id_A
                                    
                                    # Reconstruct frozen neighbor
                                    other_m = nnx.merge(m_gdefs[other_id], all_m_states[other_id])
                                    other_pred = jax.lax.stop_gradient(other_m(inter.points, use_fast_math=False))
                                    other_ns = jax.lax.stop_gradient(get_ns_residuals(other_m, inter.points, batch_derivatives_fn, Re, False))
                                    
                                    # Live targets
                                    my_pred = my_m(inter.points, use_fast_math=False)
                                    my_ns = get_ns_residuals(my_m, inter.points, batch_derivatives_fn, Re, False)
                                    
                                    diff_x = my_ns[0] - other_ns[0]
                                    diff_y = my_ns[1] - other_ns[1]
                                    diff_cont = my_ns[2] - other_ns[2]
                                    loss_int_r = jnp.mean(jnp.square(diff_x) + jnp.square(diff_y) + jnp.square(diff_cont))
                                    loss_int_avg = jnp.mean(jnp.square(my_pred - (my_pred + other_pred) / 2.0))

                                    w_loss = w_loss + my_w.int_res.value * loss_int_r + my_w.int_avg.value * loss_int_avg
                            return w_loss
                        return objective

                # Create and compile the solver for this specific subdomain
                # Keep maxls low to prevent massive compile times
                solver = jaxopt.LBFGS(fun=build_obj(active_sid), maxiter=inner_lbfgs_steps, tol=args.lbfgs_tol, history_size=args.history_size, maxls=args.maxls)
                compiled_solver = jax.jit(solver.run).lower(m_states[active_sid], (w_states[active_sid], m_states)).compile()
                
                lbfgs_updates[active_sid] = compiled_solver

            t1_comp_lbfgs = time.time()
            lbfgs_compile_time = t1_comp_lbfgs - t0_comp_lbfgs
            print(f"Compilation finished in {lbfgs_compile_time:.2f} seconds.")

            print("\n--- Executing Decoupled L-BFGS Alternating Loop ---")
            t0_exec_lbfgs = time.time()
            
            with nvtx.annotate(message="actual_lbfgs", color="blue"):
                for loop in range(outer_lbfgs_loops):
                    print(f"\n--- Outer Loop {loop+1}/{outer_lbfgs_loops} ---")
                    for sid in sids:
                        print(f"Optimizing Subdomain {sid} for {inner_lbfgs_steps} steps...")
                        
                        fixed_args = (w_states[sid], m_states)
                        
                        opt_m_state, lbfgs_state = lbfgs_updates[sid](m_states[sid], fixed_args)
                        jax.block_until_ready(lbfgs_state)
                        
                        print(f"  -> Stopped at iteration: {lbfgs_state.iter_num.item()}")
                        
                        m_states[sid] = opt_m_state
                    
            t1_exec_lbfgs = time.time()
            lbfgs_exec_time = t1_exec_lbfgs - t0_exec_lbfgs
            print(f"\nDecoupled L-BFGS Execution Time: {lbfgs_exec_time:.2f} seconds")

            print(f"Saving final model states...")
            for sid in sids:
                final_model_state = m_states[sid]

                old_ts = train_states[sid]
                old_m, old_w, old_am, old_aw = nnx.merge(old_ts.graphdef, old_ts.nnx_state)
                nnx.update(old_m, final_model_state)

                _, new_nnx_state = nnx.split((old_m, old_w, old_am, old_aw))
                train_states[sid] = old_ts.replace(nnx_state=new_nnx_state)
                
                if not args.nsys:
                    checkpointer.save(os.path.join(save_dir, f"{args.name}_{sid}_final"), final_model_state)
            
            if not args.nsys:
                checkpointer.wait_until_finished()

            print("Final model states saved!")
                    
        print("\n--- Final Training Losses ---")

        if args.fbpinn:
            graphdefs_dict, states_dict = {}, {}
            for sid, ts in train_states.items():
                m, _, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
                g, s = nnx.split(m)
                graphdefs_dict[sid] = g
                states_dict[sid] = s
                
            fbpinn_ansatz = create_fbpinn_ansatz(graphdefs_dict, domain_rects_dict, args.overlap, args.tmp_xy)
            def global_callable(eval_pts, use_fast_math=False):
                return fbpinn_ansatz(eval_pts, states_dict, active_sid=None, use_fast_math=use_fast_math)
            
            for sid, ts in train_states.items():
                _, weights, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
                w_loss, nw_loss = compute_base_total_loss(
                    global_callable, weights, ts.data, batch_derivatives_fn, Re, False, epochs, args.warmup, args.tmp_xy
                )
                print(f"Subdomain({sid}) [Evaluated Globally]: Weighted: {w_loss.item():.8f} \t Non-weighted: {nw_loss.item():.8f}")
        else:
            for sid, ts in train_states.items():
                model, weights, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
                w_loss, nw_loss = compute_base_total_loss(
                    model, weights, ts.data, batch_derivatives_fn, Re, False, epochs, args.warmup 
                )
                print(f"Subdomain({sid}): Weighted: {w_loss.item():.8f} \t Non-weighted: {nw_loss.item():.8f}")
        
        if args.adam_only:
            total_compile_time = adam_compile_time / 60
            total_exec_time = adam_exec_time / 60
        else:
            total_compile_time = (adam_compile_time + lbfgs_compile_time) / 60
            total_exec_time = (adam_exec_time + lbfgs_exec_time) / 60
        total_time = total_compile_time + total_exec_time
            
        print("\n\nTotal stats: ")
        print(f"\tTotal Compile Time: {(total_compile_time):.2f} min")
        print(f"\tTotal Execution Time: {(total_exec_time):.2f} min")
        print(f"\nTotal Compile+Execution Time: {(total_time):.2f} min")
     
    device = jax.local_devices(backend="gpu")[0]
    stats = device.memory_stats()

    peak_vram_allocated = stats['peak_bytes_in_use']
    current_vram_allocated = stats['bytes_in_use']

    print(f"\nPeak VRAM allocated: {peak_vram_allocated / (1024 ** 3):.3f} GB")
    print(f"Current VRAM allocated: {current_vram_allocated / (1024 ** 3):.3f} GB\n")

    # =====[ Evaluation phase ]===== #
    
    print(f"\n=====[ Re = {Re} | {name} ]=====\n")
    dataset_name = os.path.basename(args.dataset_dir)
    if not args.adam_only:
        print("\n" + "-" * 50)
        print("Final (L-BFGS) Models:\n")
        
        final_models = {}
        for sid, ts in train_states.items():
            m, _, _, _ = nnx.merge(ts.graphdef, ts.nnx_state)
            final_models[sid] = m
            
        evaluate_universal_architecture(
            final_models, domain_rects, interfaces, N_sd, 
            f"{args.dataset_dir}/{dataset_name}", 
            batch_derivatives_fn, Re, args.fbpinn, args.overlap, args.tmp_xy
        )

    print("Okay, bye.")
