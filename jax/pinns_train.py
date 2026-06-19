import os
import sys
import time

import jax
import jax.numpy as jnp
import optax
import jaxopt
import argparse
import orbax.checkpoint as ocp

# Only for saving indermediate data
import numpy as np
import pandas as pd

from flax import nnx
from functools import partial

from dataclasses import dataclass as configclass, fields

import nvtx

from train_utils import *

@configclass
class Config(BaseConfig):
    two_headed: bool = False
    test_data_path: str = "/home/users/nspyrop/flow_pinn/acc_analysis/data/test_set.npy"
    
def create_pinn_model(mode, layers, neurons, activation, two_headed=False):
    network_layers = (2, *([neurons] * layers), 7 if mode=="phi" else 3)
    if mode == "phi" and two_headed:
        return TwoHeadedPhiPINN(network_layers, nnx.Rngs(42), activation=activation)
    return MODELS[mode](network_layers, nnx.Rngs(42), activation=activation)

def create_phi_derivative_fn():
    def compute_derivatives(model, xy_single, use_fast_math):
        def f(xy):
            return model(xy[None, :], use_fast_math=use_fast_math)[0]
        
        dir_x = jnp.array([1.0, 0.0], dtype=jnp.float32)
        dir_y = jnp.array([0.0, 1.0], dtype=jnp.float32)

        pred, df_dx = jax.jvp(f, (xy_single, ), (dir_x, ))
        _, df_dy = jax.jvp(f, (xy_single, ), (dir_y, ))

        u, v, p = pred[0], pred[1], pred[2]
        phi1, phi2, phi3, phi4 = pred[3], pred[4], pred[5], pred[6]

        u_x, v_x, p_x = df_dx[0], df_dx[1], df_dx[2]
        u_y, v_y, p_y = df_dy[0], df_dy[1], df_dy[2]

        phi1_x = df_dx[3]
        phi3_x = df_dx[5]
        phi2_y = df_dy[4]
        phi4_y = df_dy[6]

        return u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, phi1, phi2, phi3, phi4, phi1_x, phi2_y, phi3_x, phi4_y

    return jax.vmap(compute_derivatives, in_axes=(None, 0, None))

def compute_unified_loss(model, weights: LossWeights, data: DomainData, 
                         batch_derivatives_fn, Re, use_fast_math, epoch, mode, warmup=0):
    mask_dom = (jnp.arange(data.xy_pad.shape[0]) < data.active_dom)[:, None].astype(jnp.float32)
    mask_dom_flat = mask_dom.flatten()
    sum_mask_dom = jnp.maximum(jnp.sum(mask_dom_flat), 1.0)
    
    c3 = jnp.array(1.0 / 3.0, dtype=jnp.float32)
    c9 = jnp.array(1.0 / 9.0, dtype=jnp.float32)
    c5_Re = jnp.array(1.0 / (5.0 * Re), dtype=jnp.float32)

    phi1_loss = phi2_loss = phi3_loss = phi4_loss = 0.0

    if mode == "phi":
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, phi1, phi2, phi3, phi4, phi1_x, phi2_y, phi3_x, phi4_y = batch_derivatives_fn(model, data.xy_pad, use_fast_math)
        
        phi1_loss = jnp.sum(jnp.square((phi1 - u_x).flatten()) * mask_dom_flat) / sum_mask_dom
        phi2_loss = jnp.sum(jnp.square((phi2 - u_y).flatten()) * mask_dom_flat) / sum_mask_dom
        phi3_loss = jnp.sum(jnp.square((phi3 - v_x).flatten()) * mask_dom_flat) / sum_mask_dom
        phi4_loss = jnp.sum(jnp.square((phi4 - v_y).flatten()) * mask_dom_flat) / sum_mask_dom

        nav_x_res = (c3 * u * phi1 + v * phi2) + c3 * p_x - c5_Re * (c9 * phi1_x + phi2_y)
        nav_y_res = (c3 * u * phi3 + v * phi4) + p_y - c5_Re * (c9 * phi3_x + phi4_y)
        cont_res = c3 * phi1 + phi4

    else: # pinn, xy, tfc
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = batch_derivatives_fn(model, data.xy_pad, use_fast_math)
        
        nav_x_res = (c3 * u * u_x + v * u_y) + c3 * p_x - c5_Re * (c9 * u_xx + u_yy)
        nav_y_res = (c3 * u * v_x + v * v_y) + p_y - c5_Re * (c9 * v_xx + v_yy)
        cont_res = c3 * u_x + v_y

    # Calculate final PDE losses with warmup multiplier
    pde_mult = jnp.where(epoch < warmup, 0.0, 1.0)
    #pde_mult = jnp.clip((epoch - warmup) / 5000.0, 0.0, 1.0)
    
    nav_x_loss = pde_mult * (jnp.sum(jnp.square(nav_x_res.flatten()) * mask_dom_flat) / sum_mask_dom)
    nav_y_loss = pde_mult * (jnp.sum(jnp.square(nav_y_res.flatten()) * mask_dom_flat) / sum_mask_dom)
    cont_loss  = pde_mult * (jnp.sum(jnp.square(cont_res.flatten()) * mask_dom_flat) / sum_mask_dom)

    obst_loss = 0.0
    if data.obst_data.shape[0] > 0:
        obst_pred = model(data.obst_data, use_fast_math=use_fast_math)
        obst_loss = jnp.mean(jnp.square(obst_pred[:, 0:1]) + jnp.square(obst_pred[:, 1:2]))

    inlet_loss = outlet_loss = wall1_loss = wall2_loss = 0.0

    if mode in ["pinn", "phi"]:
        # Stack all boundaries for a single efficient forward pass
        bc_domain = jnp.vstack([data.in_pad, data.out_pad, data.w1_pad, data.w2_pad])
        pred_mega = model(bc_domain, use_fast_math=use_fast_math)
        
        idx1 = data.in_pad.shape[0]
        idx2 = idx1 + data.out_pad.shape[0]
        idx3 = idx2 + data.w1_pad.shape[0]
        idx4 = idx3 + data.w2_pad.shape[0]

        # Inlet
        if data.in_pad.shape[0] > 0:
            mask_in = (jnp.arange(data.in_pad.shape[0]) < data.active_in)[:, None].astype(jnp.float32)
            u_in, v_in = pred_mega[:idx1, 0:1], pred_mega[:idx1, 1:2]
            in_target = 6.0 * (data.in_pad[:, 1:2] - jnp.square(data.in_pad[:, 1:2]))
            in_res = jnp.square(u_in - in_target) + jnp.square(v_in)
            inlet_loss = jnp.sum(in_res * mask_in) / jnp.maximum(jnp.sum(mask_in), 1.0)

        # Outlet
        if data.out_pad.shape[0] > 0:
            mask_out = (jnp.arange(data.out_pad.shape[0]) < data.active_out)[:, None].astype(jnp.float32)
            p_out = pred_mega[idx1:idx2, 2:3]
            outlet_loss = jnp.sum(jnp.square(p_out) * mask_out) / jnp.maximum(jnp.sum(mask_out), 1.0)

        # Wall 1 (y=0)
        if data.w1_pad.shape[0] > 0:
            mask_w1 = (jnp.arange(data.w1_pad.shape[0]) < data.active_w1)[:, None].astype(jnp.float32)
            u_w1, v_w1 = pred_mega[idx2:idx3, 0:1], pred_mega[idx2:idx3, 1:2]
            w1_res = jnp.square(u_w1) + jnp.square(v_w1)
            wall1_loss = jnp.sum(w1_res * mask_w1) / jnp.maximum(jnp.sum(mask_w1), 1.0)

        # Wall 2 (y=1)
        if data.w2_pad.shape[0] > 0:
            mask_w2 = (jnp.arange(data.w2_pad.shape[0]) < data.active_w2)[:, None].astype(jnp.float32)
            u_w2, v_w2 = pred_mega[idx3:idx4, 0:1], pred_mega[idx3:idx4, 1:2]
            w2_res = jnp.square(u_w2) + jnp.square(v_w2)
            wall2_loss = jnp.sum(w2_res * mask_w2) / jnp.maximum(jnp.sum(mask_w2), 1.0)

    weighted_loss = (
        weights.navierx.value * nav_x_loss + 
        weights.naviery.value * nav_y_loss + 
        weights.cont.value * cont_loss +
        weights.obst.value * obst_loss +
        weights.inlet.value * inlet_loss + 
        weights.outlet.value * outlet_loss + 
        weights.wall1.value * wall1_loss + 
        weights.wall2.value * wall2_loss
    )

    non_weighted_loss = nav_x_loss + nav_y_loss + cont_loss + obst_loss + inlet_loss + outlet_loss + wall1_loss + wall2_loss

    if mode == "phi":
        weighted_loss += (
            weights.phi1.value * phi1_loss + 
            weights.phi2.value * phi2_loss + 
            weights.phi3.value * phi3_loss + 
            weights.phi4.value * phi4_loss
        )
        non_weighted_loss += (phi1_loss + phi2_loss + phi3_loss + phi4_loss)

    return weighted_loss, non_weighted_loss

def unified_rard_sampling(key, model, batch_derivatives_fn, Re, use_fast_math, mode,
                          num_dom=1500, num_w1=7, num_w2=7, num_in=10, num_out=10, k=2.0, 
                          cand_dom_size=10000, cand_bc_size=1000):
    
    keys = jax.random.split(key, 12)

    cand_dom = generate_domain_points(keys[0], cand_dom_size)
    
    c3 = jnp.array(1.0 / 3.0, dtype=jnp.float32)
    c9 = jnp.array(1.0 / 9.0, dtype=jnp.float32)
    c5_Re = jnp.array(1.0 / (5.0 * Re), dtype=jnp.float32)

    if mode == "phi":
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, phi1, phi2, phi3, phi4, phi1_x, phi2_y, phi3_x, phi4_y = batch_derivatives_fn(model, cand_dom, use_fast_math)
        nav_x_res = jnp.abs(c3 * u * phi1 + v * phi2 + c3 * p_x - c5_Re * (c9 * phi1_x + phi2_y))
        nav_y_res = jnp.abs(c3 * u * phi3 + v * phi4 + p_y - c5_Re * (c9 * phi3_x + phi4_y))
        cont_res = jnp.abs(c3 * phi1 + phi4)
    else:
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = batch_derivatives_fn(model, cand_dom, use_fast_math)
        nav_x_res = jnp.abs(c3 * u * u_x + v * u_y + c3 * p_x - c5_Re * (c9 * u_xx + u_yy))
        nav_y_res = jnp.abs(c3 * u * v_x + v * v_y + p_y - c5_Re * (c9 * v_xx + v_yy))
        cont_res = jnp.abs(c3 * u_x + v_y)

    res_dom = nav_x_res + nav_y_res + cont_res
    
    idx_dom = compute_probs_and_sample(keys[3], res_dom, num_dom, k)
    new_dom = cand_dom[idx_dom]

    if mode in ["pinn", "phi"]:
        cand_w1 = generate_wall_points(keys[1], cand_bc_size, 1.0)
        cand_w2 = generate_wall_points(keys[2], cand_bc_size, 0.0)
        cand_in = generate_inlet_points(cand_bc_size, random_key=keys[10])
        cand_out = generate_outlet_points(cand_bc_size, random_key=keys[11])

        xy_mega = jnp.vstack([cand_in, cand_out, cand_w1, cand_w2])
        pred_mega = model(xy_mega, use_fast_math=use_fast_math)

        idx1 = cand_bc_size
        idx2 = cand_bc_size * 2
        idx3 = cand_bc_size * 3

        u_in_pred, v_in_pred = pred_mega[:idx1, 0:1], pred_mega[:idx1, 1:2]
        p_out_pred = pred_mega[idx1:idx2, 2:3]
        u_w1_pred, v_w1_pred = pred_mega[idx2:idx3, 0:1], pred_mega[idx2:idx3, 1:2]
        u_w2_pred, v_w2_pred = pred_mega[idx3:, 0:1], pred_mega[idx3:, 1:2]

        in_target = 6.0 * (cand_in[:, 1:2] - jnp.square(cand_in[:, 1:2]))
        res_in = jnp.abs(u_in_pred - in_target) + jnp.abs(v_in_pred)
        res_out = jnp.abs(p_out_pred)
        res_w1 = jnp.abs(u_w1_pred) + jnp.abs(v_w1_pred)
        res_w2 = jnp.abs(u_w2_pred) + jnp.abs(v_w2_pred)

        idx_in = compute_probs_and_sample(keys[4], res_in, num_in, k)
        idx_out = compute_probs_and_sample(keys[5], res_out, num_out, k)
        idx_w1 = compute_probs_and_sample(keys[6], res_w1, num_w1, k)
        idx_w2 = compute_probs_and_sample(keys[7], res_w2, num_w2, k)

        return new_dom, cand_in[idx_in], cand_out[idx_out], cand_w1[idx_w1], cand_w2[idx_w2]
    else:
        return new_dom

def adam_train_step(model, mode, weights: LossWeights, data:DomainData, adam_net, batch_derivatives_fn,
                    Re, use_fast_math, epoch, warmup):
    def objective_fn(args):
        model, weights = args
        w_loss, nw_loss = compute_unified_loss(
            model, weights, data, batch_derivatives_fn, Re, use_fast_math, epoch, mode, warmup
        )
        return w_loss, nw_loss
    
    (w_loss, nw_loss), grads = nnx.value_and_grad(objective_fn, has_aux=True)((model, weights))
    grad_model, grad_weights = grads
    adam_net.update(grad_model)

    return grad_weights, w_loss, nw_loss

@partial(jax.jit, static_argnames=(
    "batch_derivatives_fn", "Re", "mode", "num_new_dom", "num_new_in", "num_new_out",
    "num_new_w1", "num_new_w2", "rard_freq", "rard_max", "dw_freq", "dw_max", "warmup" 
))
def monolithic_adam(epochs, init_state, batch_derivatives_fn, Re, mode, num_new_dom,
                    num_new_in, num_new_out, num_new_w1, num_new_w2, rard_freq, rard_max,
                    dw_freq, dw_max, warmup):
    def body_loop(epoch, state):
        (graphdef, nnx_state, data, loss_history, key) = state

        model, weights, adam_net, adam_weights = nnx.merge(graphdef, nnx_state)

        w_grads, w_loss, nw_loss = adam_train_step(
            model, mode, weights, data, adam_net, batch_derivatives_fn, 
            Re, False, epoch, warmup
        )

        loss_history = jnp.roll(loss_history, -1)
        loss_history = loss_history.at[-1].set(w_loss)

        def print_progress(_):
            jax.debug.print("Adam Epoch {e}: Non-weighted = {nw:.4f}, Weighted = {w:.4f}", 
                            e=epoch, nw=nw_loss, w=w_loss)

        jax.lax.cond(epoch % 500 == 0, print_progress, lambda _: None, operand=None)
        
        w_cond = jnp.logical_and(
            epoch % dw_freq == 0,
            jnp.logical_and(
                jnp.logical_and(
                    epoch > warmup,
                    epoch < dw_max
                ),
                jnp.logical_and(
                    loss_history[-1] < loss_history[-2],
                    jnp.logical_and(
                        loss_history[-2] < loss_history[-3],
                        loss_history[-1] < loss_history[-10]
                    )
                )
            )
        )

        graphdef_weights_adam, state_weights_adam = nnx.split((weights, adam_weights))
        def apply_weight_update(args):
            both_state, weights_grads = args
            weights_module, adam_weights_module = nnx.merge(graphdef_weights_adam, both_state)
            
            negative_grads = jax.tree.map(lambda g: -g, weights_grads)
            adam_weights_module.update(negative_grads)
            
            current_w_state = nnx.state(weights_module)
            positive_w_state = jax.tree.map(lambda w: jnp.maximum(w, 1e-4), current_w_state)
            nnx.update(weights_module, positive_w_state)

            _, new_state = nnx.split((weights_module, adam_weights_module))
            return new_state
        
        def skip_weight_update(args):
            both_state, _ = args
            return both_state
        
        new_state_weights_adam = jax.lax.cond(
            w_cond, apply_weight_update, skip_weight_update, (state_weights_adam, w_grads)
        )
        nnx.update((weights, adam_weights), new_state_weights_adam)

        rard_cond = jnp.logical_and(
            epoch % rard_freq == 0,
            jnp.logical_and(epoch > warmup, epoch < rard_max)
        )

        def apply_rard(data_and_key):
            curr_data, k = data_and_key
            k, rard_key = jax.random.split(k)
            jax.debug.print("-----> RAR-D epoch: {e}", e=epoch)
            
            if mode in ["pinn", "phi"]:
                new_dom, new_in, new_out, new_w1, new_w2 = unified_rard_sampling(
                    rard_key, model, batch_derivatives_fn, Re, False, mode,
                    num_dom=num_new_dom, num_in=num_new_in, num_out=num_new_out, 
                    num_w1=num_new_w1, num_w2=num_new_w2
                )
                
                # Update all buffers
                new_data = curr_data.replace(
                    xy_pad=jax.lax.dynamic_update_slice(curr_data.xy_pad, new_dom, (curr_data.active_dom, 0)),
                    active_dom=curr_data.active_dom + num_new_dom,
                    in_pad=jax.lax.dynamic_update_slice(curr_data.in_pad, new_in, (curr_data.active_in, 0)),
                    active_in=curr_data.active_in + num_new_in,
                    out_pad=jax.lax.dynamic_update_slice(curr_data.out_pad, new_out, (curr_data.active_out, 0)),
                    active_out=curr_data.active_out + num_new_out,
                    w1_pad=jax.lax.dynamic_update_slice(curr_data.w1_pad, new_w1, (curr_data.active_w1, 0)),
                    active_w1=curr_data.active_w1 + num_new_w1,
                    w2_pad=jax.lax.dynamic_update_slice(curr_data.w2_pad, new_w2, (curr_data.active_w2, 0)),
                    active_w2=curr_data.active_w2 + num_new_w2
                )
            else:
                new_dom = unified_rard_sampling(
                    rard_key, model, batch_derivatives_fn, Re, False, mode,
                    num_dom=num_new_dom
                )
                
                # Update ONLY domain buffers
                new_data = curr_data.replace(
                    xy_pad=jax.lax.dynamic_update_slice(curr_data.xy_pad, new_dom, (curr_data.active_dom, 0)),
                    active_dom=curr_data.active_dom + num_new_dom
                )

            return (new_data, k)

        def skip_rard(data_and_key):
            return data_and_key
        
        (data, key) = jax.lax.cond(rard_cond, apply_rard, skip_rard, (data, key))

        _, new_nnx_state = nnx.split((model, weights, adam_net, adam_weights))
        new_state = (graphdef, new_nnx_state, data, loss_history, key)
        
        return new_state


    return jax.lax.fori_loop(0, epochs, body_loop, init_state)

def calculate_relative_l2_error(model, data, H, L, Umean, rho):    
    valid_mask = ~jnp.isnan(data).any(axis=1)
    clean_data = data[valid_mask]
    
    num_nans = data.shape[0] - clean_data.shape[0]
    if num_nans > 0:
        print(f"\t>>> Filtered {num_nans} NaN points from COMSOL grid.")
        
    x_star = clean_data[:, 0:1] / L
    y_star = clean_data[:, 1:2] / H
    vel_mag_comsol = clean_data[:, 2:3] / Umean
    p_comsol_star = clean_data[:, 3:4] / (rho * Umean**2)

    model.eval() 
    pred = model(jnp.hstack([x_star, y_star]))
    u_pinn = pred[:, 0:1]
    v_pinn = pred[:, 1:2]
    p_pinn = pred[:, 2:3]
    vel_mag_pinn = jnp.sqrt(u_pinn**2 + v_pinn**2)

    error_vel = jnp.linalg.norm(vel_mag_pinn - vel_mag_comsol) / jnp.linalg.norm(vel_mag_comsol)
    error_p = jnp.linalg.norm(p_pinn - p_comsol_star) / jnp.linalg.norm(p_comsol_star)

    return error_vel.item(), error_p.item()

def evaluate_unified_metrics(model, data_tensor, Re, batch_derivatives_fn, mode, comsol_tensor):
    DOM_START, DOM_END = 0, 120000
    IN_START, IN_END = DOM_END, DOM_END + 2000
    OUT_START, OUT_END = IN_END, IN_END + 2000
    W1_START, W1_END = OUT_END, OUT_END + 2000
    W2_START, W2_END = W1_END, W1_END + 2000
    OBST_START, OBST_END = W2_END, W2_END + 2000

    xy_dom = data_tensor[DOM_START:DOM_END]
    
    c3 = jnp.array(1.0 / 3.0, dtype=jnp.float32)
    c9 = jnp.array(1.0 / 9.0, dtype=jnp.float32)
    c5_Re = jnp.array(1.0 / (5.0 * Re), dtype=jnp.float32)

    loss_phi = loss_phi1 = loss_phi2 = loss_phi3 = loss_phi4 = 0.0

    if mode == "phi":
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, phi1, phi2, phi3, phi4, phi1_x, phi2_y, phi3_x, phi4_y = batch_derivatives_fn(model, xy_dom, False)
        # res_mx = c3 * (u * phi1 + v * phi2) + c3 * p_x - c5_Re * (c9 * phi1_x + phi2_y)
        # res_my = c3 * (u * phi3 + v * phi4) + p_y - c5_Re * (c9 * phi3_x + phi4_y)
        res_mx = c3 * (u * u_x) + (v * u_y) + c3 * p_x - c5_Re * (c9 * phi1_x + phi2_y)
        res_my = c3 * (u * v_x) + (v * v_y) + p_y - c5_Re * (c9 * phi3_x + phi4_y)
        
        loss_phi1 = jnp.mean(jnp.square(phi1 - u_x))
        loss_phi2 = jnp.mean(jnp.square(phi2 - u_y))
        loss_phi3 = jnp.mean(jnp.square(phi3 - v_x))
        loss_phi4 = jnp.mean(jnp.square(phi4 - v_y))
        loss_phi = loss_phi1 + loss_phi2 + loss_phi3 + loss_phi4
        # res_cont = c3 * phi1 + phi4
    else:
        u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy = batch_derivatives_fn(model, xy_dom, False)
        res_mx = c3 * (u * u_x) + (v * u_y) + c3 * p_x - c5_Re * (c9 * u_xx + u_yy)
        res_my = c3 * (u * v_x) + (v * v_y) + p_y - c5_Re * (c9 * v_xx + v_yy)

    res_cont = c3 * u_x + v_y

    loss_navx = jnp.mean(jnp.square(res_mx))
    loss_navy = jnp.mean(jnp.square(res_my))
    loss_cont = jnp.mean(jnp.square(res_cont))
    loss_pde = loss_navx + loss_navy + loss_cont

    xy_bcs = data_tensor[IN_START:OBST_END]
    pred_bcs = model(xy_bcs)
    
    idx1 = IN_END - IN_START
    idx2 = idx1 + (OUT_END - OUT_START)
    idx3 = idx2 + (W1_END - W1_START)
    idx4 = idx3 + (W2_END - W2_START)

    # Inlet
    u_in, v_in = pred_bcs[:idx1, 0:1], pred_bcs[:idx1, 1:2]
    y_in = xy_bcs[:idx1, 1:2]
    u_in_target = 6.0 * y_in * (1.0 - y_in)
    loss_inlet = jnp.mean(jnp.square(u_in - u_in_target) + jnp.square(v_in))

    # Outlet
    loss_outlet = jnp.mean(jnp.square(pred_bcs[idx1:idx2, 2:3]))

    # Walls & Obstacle
    loss_wall1 = jnp.mean(jnp.square(pred_bcs[idx2:idx3, 0:1]) + jnp.square(pred_bcs[idx2:idx3, 1:2]))
    loss_wall2 = jnp.mean(jnp.square(pred_bcs[idx3:idx4, 0:1]) + jnp.square(pred_bcs[idx3:idx4, 1:2]))
    loss_cyl = jnp.mean(jnp.square(pred_bcs[idx4:, 0:1]) + jnp.square(pred_bcs[idx4:, 1:2]))

    total_loss = loss_pde + loss_inlet + loss_outlet + loss_wall1 + loss_wall2 + loss_cyl + loss_phi

    print(f"\n--- Residual Metrics (MSE) [{mode.upper()}] ---")
    print(f"PDE Residual:   {loss_pde:.6e}")
    print(f"  -> NavX:      {loss_navx:.6e}")
    print(f"  -> NavY:      {loss_navy:.6e}")
    print(f"  -> Cont:      {loss_cont:.6e}")
    if mode == "phi":
        print(f"Phi Loss:       {loss_phi:.6e}")
        print(f"  -> Phi1:    {loss_phi1:.6e}")
        print(f"  -> Phi2:    {loss_phi2:.6e}")
        print(f"  -> Phi3:    {loss_phi3:.6e}")
        print(f"  -> Phi4:    {loss_phi4:.6e}")    
    print(f"Inlet BC:       {loss_inlet:.6e}")
    print(f"Outlet BC:      {loss_outlet:.6e}")
    print(f"Wall 1 BC:      {loss_wall1:.6e}")
    print(f"Wall 2 BC:      {loss_wall2:.6e}")
    print(f"Obstacle BC:    {loss_cyl:.6e}")
    print(f"------------------------------------")
    print(f"Total Loss:     {total_loss:.6e}")
    print(f"------------------------------------")

    H = 1.0
    L = 3 * H
    R = 0.1 * H
    rho = 1.23
    mu = 1.78e-5
    Umean = (mu * Re) / (2 * rho * R)
    error_vel, error_p = calculate_relative_l2_error(model, comsol_tensor, H, L, Umean, rho)
    print(f"Relative L2 Error in Velocity Magnitude: {error_vel * 100:.3f}%")
    print(f"Relative L2 Error in Pressure: {error_p * 100:.3f}%")

def create_domain_data(master_key, args):
    dom_key, w1_key, w2_key = jax.random.split(master_key, 3)

    xy_domain = generate_domain_points(dom_key, args.n_dom)
    inlet_data = generate_inlet_points(args.n_inlet)
    outlet_data = generate_outlet_points(args.n_inlet)
    wall1_data = generate_wall_points(w1_key, args.n_wall, 1.0)
    wall2_data = generate_wall_points(w2_key, args.n_wall, 0.0)
    obst_data = generate_obstacle_points(args.n_obst)

    rard_steps = int((args.rard_max - args.warmup) // args.rard_f)
    if rard_steps < 0: rard_steps = 0
    
    max_dom = args.n_dom + (rard_steps * args.n_new_dom)
    max_in = args.n_inlet + (rard_steps * args.n_new_in)
    max_out = args.n_inlet + (rard_steps * args.n_new_out)
    max_w1 = args.n_wall + (rard_steps * args.n_new_w1)
    max_w2 = args.n_wall + (rard_steps * args.n_new_w2)

    return DomainData(
        xy_pad=jnp.zeros((max_dom, 2), dtype=jnp.float32).at[:args.n_dom].set(xy_domain),
        active_dom=jnp.array(args.n_dom, dtype=jnp.int32),
        in_pad=jnp.zeros((max_in, 2), dtype=jnp.float32).at[:args.n_inlet].set(inlet_data),
        active_in=jnp.array(args.n_inlet, dtype=jnp.int32),
        out_pad=jnp.zeros((max_out, 2), dtype=jnp.float32).at[:args.n_inlet].set(outlet_data),
        active_out=jnp.array(args.n_inlet, dtype=jnp.int32),
        w1_pad=jnp.zeros((max_w1, 2), dtype=jnp.float32).at[:args.n_wall].set(wall1_data),
        active_w1=jnp.array(args.n_wall, dtype=jnp.int32),
        w2_pad=jnp.zeros((max_w2, 2), dtype=jnp.float32).at[:args.n_wall].set(wall2_data),
        active_w2=jnp.array(args.n_wall, dtype=jnp.int32),
        obst_data=obst_data
    )

if __name__ == "__main__":
    print("Checking for JAX GPU availability...")

    if jax.default_backend() != 'gpu':
        sys.exit("ERROR: JAX is running on the CPU! Check your CUDA drivers and JAX installation.")

    gpu_devices = jax.devices('gpu')
    print(f"SUCCESS: JAX is connected to {len(gpu_devices)} GPU(s).")
    for dev in gpu_devices:
        print(f" -> {dev.device_kind}")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="pinn", choices=["pinn", "xy", "phi", "tfc"])
    parser.add_argument("--scheduler", type=str, default="const", choices=["const", "decay", "steps"])
    parser.add_argument("--lr_steps", type=float, nargs='+', default=[1e-3, 5e-4, 1e-4, 5e-5, 1e-5])
    parser.add_argument("--lr_bounds", type=int, nargs='+', default=[15000, 30000, 45000, 60000])
    for field in fields(Config):
        if field.default == None:
            parser.add_argument(f"--{field.name}", type=field.type, required=True)
        elif isinstance(field.default, bool):
            parser.add_argument(f"--{field.name}", action="store_true")
        else:
            parser.add_argument(f"--{field.name}", type=field.type, default=field.default)
    args = parser.parse_args()

    for arg, value in vars(args).items():
        print(f"{arg:>15} : {value}")

    if args.nsys:
        epochs = 20
        iters = 20
    else:
        epochs = args.epochs
        iters = args.iters

    master_key = jax.random.PRNGKey(42)
    
    data = create_domain_data(master_key, args)

    model = create_pinn_model(args.mode, args.layers, args.neurons, args.activation)
    weights = LossWeights(phi_weights=(args.mode=="phi"))
    batch_derivatives_fn = create_phi_derivative_fn() if args.mode == "phi" else create_derivative_fn()

    if args.scheduler == "decay":
        lr_schedule = optax.exponential_decay(
            init_value=1e-3,
            transition_steps=5000,
            decay_rate=0.9,
            end_value=1e-6
        )
    elif args.scheduler == "steps":
        schedules = [optax.constant_schedule(lr) for lr in args.lr_steps]
        lr_schedule = optax.join_schedules(
            schedules=schedules,
            boundaries=args.lr_bounds
        )
    else:
        lr_schedule = optax.constant_schedule(1e-3)
        
    adam_net = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(10.0), optax.adam(lr_schedule)))
    adam_weights = nnx.Optimizer(weights, optax.adam(args.dw_lr))

    print(f"\n--- Starting Adam Training [{args.mode.upper()}] ---")
    graphdef, nnx_state = nnx.split((model, weights, adam_net, adam_weights))
    init_state = (graphdef, nnx_state, data, jnp.ones(10, dtype=jnp.float32), master_key)

    print("\n--- Compiling Adam (AOT) ---")
    t0_comp_adam = time.time()
    compiled_adam = monolithic_adam.lower(
        epochs, init_state, batch_derivatives_fn, args.re, args.mode, 
        args.n_new_dom, args.n_new_in, args.n_new_out, args.n_new_w1, args.n_new_w2,
        args.rard_f, args.rard_max, args.dw_f, args.dw_max, args.warmup
    ).compile()
    t1_comp_adam = time.time()
    print(f"---> Cost Analysis: {compiled_adam.cost_analysis()}")
    print(f"---> Memory Analysis: {compiled_adam.memory_analysis()}")
    adam_compile_time = t1_comp_adam - t0_comp_adam
    print(f"Adam Compilation Time {adam_compile_time:.2f} seconds | {adam_compile_time/60:.2f} mins")

    # cudart = cdll.LoadLibrary("libcudart.so")

    print("\n--- Executing Adam ---")
    t0_exec_adam = time.time()

    if args.nsys:
        # A few warmup epochs
        warmup_state = compiled_adam(10, init_state)
        jax.block_until_ready(warmup_state)

        # cudart.cudaProfilerStart()
        with nvtx.annotate("actual_adam", color="red"):
            final_state = compiled_adam(epochs, init_state)
            jax.block_until_ready(final_state)
        # cudart.cudaProfilerStop()
    else:
        final_state = compiled_adam(epochs, init_state)
        jax.block_until_ready(final_state)

    t1_exec_adam = time.time()

    adam_exec_time = t1_exec_adam - t0_exec_adam
    print(f"Adam Execution Time: {adam_exec_time:.2f} seconds | {adam_exec_time/60:.2f} mins")

    final_nnx_state, final_data = final_state[1], final_state[2]
    nnx.update((model, weights, adam_net, adam_weights), final_nnx_state)
    
    # Save intermediate data and adam model
    if not args.nsys:
        checkpointer = ocp.StandardCheckpointer()
        save_dir = f"{args.save_path}/{args.name}"
        os.makedirs(save_dir, exist_ok=True)
        save_model(model, save_dir, f"{args.name}_adam", checkpointer)
        save_data(data, save_dir)
        save_weights(weights, save_dir)

    print(f"\n--- Starting L-BFGS Training [{args.mode.upper()}] ---")
    graphdef_net, state_net = nnx.split(model)
    graphdef_weights, state_weights = nnx.split(weights)

    def lbfgs_objective(current_net_state, fixed_weights_state):
        temp_model = nnx.merge(graphdef_net, current_net_state)
        temp_weights = nnx.merge(graphdef_weights, fixed_weights_state)
        w_loss, _ = compute_unified_loss(
            temp_model, temp_weights, final_data, batch_derivatives_fn,
            args.re, use_fast_math=False, epoch=epochs, mode=args.mode, warmup=args.warmup
        )
        return w_loss

    lbfgs = jaxopt.LBFGS(fun=lbfgs_objective, maxiter=iters, tol=args.lbfgs_tol, 
                            history_size=args.history_size, maxls=args.maxls)
    jitted_lbfgs_run = jax.jit(lbfgs.run)

    print("\n--- Compiling L-BFGS (AOT) ---")
    t0_comp_lbfgs = time.time()
    compiled_lbfgs = jitted_lbfgs_run.lower(state_net, state_weights).compile()
    t1_comp_lbfgs = time.time()
    lbfgs_compile_time = t1_comp_lbfgs - t0_comp_lbfgs
    print(f"L-BFGS Compilation Time: {lbfgs_compile_time:.2f} seconds | {lbfgs_compile_time/60:.2f} mins")

    print("\n--- Executing L-BFGS ---")
    t0_exec_lbfgs = time.time()

    # cudart.cudaProfilerStart()
    with nvtx.annotate("actual_lbfgs", color="blue"):
        lbfgs_results, lbfgs_state = compiled_lbfgs(state_net, state_weights)
        lbfgs_state.error.block_until_ready()
    # cudart.cudaProfilerStop()

    t1_exec_lbfgs = time.time()
    lbfgs_exec_time = t1_exec_lbfgs - t0_exec_lbfgs
    print(f"L-BFGS Execution Time:   {lbfgs_exec_time:.2f} seconds | {lbfgs_exec_time/60:.2f} mins\n")
        
    nnx.update(model, lbfgs_results)
    print(f"L-BFGS stopped at iteration: {lbfgs_state.iter_num.item()} / {iters}")

    if not args.nsys: save_model(model, save_dir, f"{args.name}_final", checkpointer)

    # Final losses
    final_w_loss, final_nw_loss = compute_unified_loss(
        model, weights, final_data, batch_derivatives_fn, 
        args.re, False, epochs, args.mode, args.warmup
    )
    print(f"[Final Losses] Weighted: {final_w_loss.item():.8f} \t Non-weighted: {final_nw_loss.item():.8f}")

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

    if os.path.exists(args.test_data_path) and os.path.exists(args.comsol_data_path):
        print("\nRunning Final Evaluation...")
        test_data = jnp.array(np.load(args.test_data_path), dtype=jnp.float32)
        raw_data_df = pd.read_csv(args.comsol_data_path)  
        comsol_data = jnp.array(raw_data_df[["x", "y", "U", "p"]].values, dtype=jnp.float32)
        evaluate_unified_metrics(model, test_data, args.re, batch_derivatives_fn, args.mode, comsol_data)
    else:
        print(f"\n[Warning] Test set or comsol data not found! Skipping evaluation.")
    
    print("Okay, bye.")
