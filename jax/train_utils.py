import os
import jax
import jax.numpy as jnp

from flax import nnx, struct
from jax import random
from abc import abstractmethod

import math
import numpy as np

from dataclasses import dataclass as configclass

# =====[ Generic Utilities ]===== #

@configclass
class BaseConfig:
    nsys: bool = False
    adam_only: bool = False

    name: str = None
    epochs: int = 35000
    iters: int = 10000
    warmup: int = 0
    re: int = 10

    history_size: int = 10
    maxls: int = 20
    lbfgs_tol: float = 1e-9
    
    rard_f: int = 2000
    rard_max: int = 35000
    dw_f: int = 500
    dw_max: int = 35000
    dw_lr: float = 1.0
    
    n_dom: int = 40000
    n_inlet: int = 1500
    n_wall: int = 500
    n_obst: int = 100
    n_new_dom: int = 350
    n_new_in: int = 10
    n_new_out: int = 10
    n_new_w1: int = 7
    n_new_w2: int = 7

    layers: int = 8
    neurons: int = 60
    activation: str = "tanh"

    save_path: str = "/home/users/nspyrop/flow_pinn/experiments"
    comsol_data_path: str = "/home/users/nspyrop/flow_pinn/acc_analysis/data/raw/comsol_solution_Re_10.csv"

def window_function(x, y, x_min, x_max, y_min, y_max, sigma=0.15):
    wx = nnx.sigmoid((x-x_min)/sigma) * nnx.sigmoid((x_max-x)/sigma)
    wy = nnx.sigmoid((y-y_min)/sigma) * nnx.sigmoid((y_max-y)/sigma)
    return wx * wy

def has_obstacle_points(x_min, x_max, y_min, y_max, resolution=5000):
    t = jnp.linspace(0, 2 * jnp.pi, resolution)
    x = 1/9 + jnp.cos(t) / 30
    y = 1/2 + jnp.sin(t) / 10
    
    mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    
    # Returns a boolean scalar: True if obstacle is in the rect, False otherwise
    return jnp.any(mask), mask

def compute_probs_and_sample(key, res, num_samples, k=2.0, c=0.0, mask=None):
    res_k = jnp.pow(res, k)
    
    if mask is not None:
        mask_flat = mask.flatten()
        mean_res_k = jnp.sum(res_k * mask_flat) / jnp.sum(mask_flat)
        err = res_k / mean_res_k + c
        err = err * mask_flat
    else:
        err = res_k / jnp.mean(res_k) + c

    err_norm = err / jnp.sum(err)
    err_norm = err_norm.flatten()

    indices = jax.random.choice(
        key, a=jnp.arange(len(err_norm)), shape=(num_samples,), replace=False, p=err_norm
    )
    return indices

# =====[ Class Utilities ]===== #

@struct.dataclass
class DomainData:
    xy_pad: jnp.ndarray
    active_dom: jnp.ndarray
    in_pad: jnp.ndarray
    active_in: jnp.ndarray
    out_pad: jnp.ndarray
    active_out: jnp.ndarray
    w1_pad: jnp.ndarray
    active_w1: jnp.ndarray
    w2_pad: jnp.ndarray
    active_w2: jnp.ndarray
    obst_data: jnp.ndarray

@struct.dataclass
class Rect:
    id: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def includes_inlet(self):
        return math.isclose(self.x_min, 0.0)

    def includes_outlet(self):
        return math.isclose(self.x_max, 1.0)
    
    def includes_wall1(self):
        return math.isclose(self.y_min, 0.0)
    
    def includes_wall2(self):
        return math.isclose(self.y_max, 1.0)

    def includes_obstacle(self):
        return has_obstacle_points(self.x_min, self.x_max, self.y_min, self.y_max)[0]

# =====[ Collocation Points Utilities ]===== #

def get_extended_bounds(rect: Rect, overlap):
    e_xmin = jnp.maximum(0.0, float(rect.x_min - overlap / 2.0))
    e_xmax = jnp.minimum(1.0, float(rect.x_max + overlap / 2.0))
    e_ymin = jnp.maximum(0.0, float(rect.y_min - overlap / 2.0))
    e_ymax = jnp.minimum(1.0, float(rect.y_max + overlap / 2.0))
    return e_xmin, e_xmax, e_ymin, e_ymax

# The default parameters of all points generation functions should be for the whole computational domain: (x,y) in [0, 1]x[0, 1]
def generate_domain_points(key, num_points, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, extras=1.2):
    key_x, key_y, key_sort = random.split(key, 3)

    total_points = int(num_points * extras)
    x_points = random.uniform(key_x, (total_points, 1), minval=x_min, maxval=x_max)
    y_points = random.uniform(key_y, (total_points, 1), minval=y_min, maxval=y_max)
    
    valid_mask = (9*(x_points-1/9)**2 + (y_points-1/2)**2) > (1/100)
    
    # Valid points get 0.0, points inside the cylinder get a massive penalty
    penalty = jnp.where(valid_mask, 0.0, 10.0)
    
    # Add random noise (0.0 to 1.0) so we don't always sample the same valid points
    noise = random.uniform(key_sort, (total_points, 1))
    sort_scores = penalty + noise
    
    indices = jnp.argsort(sort_scores.flatten())
    
    x_masked = x_points[indices][:num_points]
    y_masked = y_points[indices][:num_points]

    return jnp.hstack([x_masked, y_masked])

def generate_inlet_points(num_points, random_key=None, y_min=0.0, y_max=1.0):
    x_inlet = jnp.zeros((num_points, 1))
    if random_key is not None:
        y_inlet = random.uniform(random_key, (num_points, 1), minval=y_min, maxval=y_max)
    else:
        y_inlet = jnp.linspace(y_min, y_max, num_points)[:, None]
    return jnp.hstack([x_inlet, y_inlet])

def generate_outlet_points(num_points, random_key=None, y_min=0.0, y_max=1.0):
    x_outlet = jnp.ones((num_points, 1))
    if random_key is not None:
        y_outlet = random.uniform(random_key, (num_points, 1), minval=y_min, maxval=y_max)
    else:
        y_outlet = jnp.linspace(y_min, y_max, num_points)[:, None]
    return jnp.hstack([x_outlet, y_outlet])

def generate_wall_points(key, num_points, wall_y, x_min=0.0, x_max=1.0):
    x_wall = random.uniform(key, (num_points, 1), minval=x_min, maxval=x_max)
    y_wall = jnp.full((num_points, 1), wall_y)
    return jnp.hstack([x_wall, y_wall])

def generate_obstacle_points(num_points, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, resolution=100000):
    has_points, mask = has_obstacle_points(x_min, x_max, y_min, y_max, resolution=resolution)
    if not has_points:
        return jnp.empty((0, 2), dtype=jnp.float32)
        
    t = jnp.linspace(0, 2 * jnp.pi, resolution, endpoint=False)
    x = 1/9 + jnp.cos(t) / 30
    y = 1/2 + jnp.sin(t) / 10
    
    valid_x = x[mask]
    valid_y = y[mask]
    
    indices = jnp.linspace(0, len(valid_x) - 1, num_points).astype(int)
    
    x_final = valid_x[indices]
    y_final = valid_y[indices]
    
    return jnp.hstack([x_final[:, None], y_final[:, None]])

# =====[ Neural Network Utilities ]===== #

ACTIVATION_FUNCTIONS = {
    "tanh": nnx.tanh,
    "swish": nnx.swish
}

def pytorch_like_bias_init(bound):
    def init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)
    return init

class BasePINN(nnx.Module):
    def __init__(self, layers: list[int], rngs: nnx.Rngs, activation: str = "tanh"):
        self.num_layers = len(layers) - 1
        if activation not in ACTIVATION_FUNCTIONS:
            raise ValueError(f"Activation '{activation}' not supported. Choose from {list(ACTIVATION_FUNCTIONS.keys())}")
        self.activation_fn = ACTIVATION_FUNCTIONS[activation]
        
        self.layers = layers
        
        kernel_init = nnx.initializers.xavier_uniform()

        for i, (d_in, d_out) in enumerate(zip(layers[:-1], layers[1:])):
            bound = 1.0 / jnp.sqrt(d_in)
            setattr(self, f"layer_{i}", nnx.Linear(
                d_in, d_out, rngs=rngs, kernel_init=kernel_init, bias_init=pytorch_like_bias_init(bound)
            ))

    def nn_raw(self, xy, use_fast_math=False):
        matmul_precision = "default" if use_fast_math else "highest"

        with jax.default_matmul_precision(matmul_precision):
            z = xy
            for i in range(self.num_layers - 1):
                layer = getattr(self, f"layer_{i}")
                z = layer(z)
                z = self.activation_fn(z)

            final_layer = getattr(self, f"layer_{self.num_layers - 1}")
            z = final_layer(z)

        # outpux shape: [Batch, 3 or 7 for phiPINN]
        return z

    @abstractmethod
    def __call__(self, x, use_fast_math=False):
        pass

class JaxPINN(BasePINN):
    def __call__(self, xy, use_fast_math=False):
        return self.nn_raw(xy, use_fast_math)

class xyPINN(BasePINN):
    def __call__(self, xy, use_fast_math=False):
        x, y = xy[:, 0:1], xy[:, 1:2] # [N, 1], [N, 1]
        
        preds = self.nn_raw(xy, use_fast_math=use_fast_math) 
        u_nn, v_nn, p_nn = preds[:, 0:1], preds[:, 1:2], preds[:, 2:3]

        inlet = 6.0 * y * (1.0 - y)
        
        u_final = (x * y * (1.0 - y)) * u_nn + inlet
        v_final = (x * y * (1.0 - y)) * v_nn
        p_final = (1.0 - x) * p_nn

        return jnp.hstack([u_final, v_final, p_final])

class tfcPINN(BasePINN):
    def __call__(self, xy, use_fast_math=False):
        x, y = xy[:, 0:1], xy[:, 1:2] # [N, 1], [N, 1]
        preds_xy = self.nn_raw(xy, use_fast_math=use_fast_math)
        preds_x0 = self.nn_raw(jnp.hstack([x, jnp.zeros_like(x)]), use_fast_math=use_fast_math)
        preds_x1 = self.nn_raw(jnp.hstack([x, jnp.ones_like(x)]), use_fast_math=use_fast_math)
        preds_0y = self.nn_raw(jnp.hstack([jnp.zeros_like(y), y]), use_fast_math=use_fast_math)
        preds_1y = self.nn_raw(jnp.hstack([jnp.ones_like(y), y]), use_fast_math=use_fast_math)
        preds_00 = self.nn_raw(jnp.array([[0.0, 0.0]], dtype=jnp.float32), use_fast_math=use_fast_math)
        preds_01 = self.nn_raw(jnp.array([[0.0, 1.0]], dtype=jnp.float32), use_fast_math=use_fast_math)

        #S_xy = 9*jnp.square(x-1/9) + jnp.square(y-1/2) - 1/100 # [N, 1]
        #S_xy_hat = 1.0 - jnp.exp(-self.beta*S_xy)
        #S_0y = 9*jnp.square(1/9) + jnp.square(y-1/2) - 1/100
        #S_0y_hat = 1.0 - jnp.exp(-self.beta*S_0y)
        
        u_xy = preds_xy[:, 0:1]
        u_x0 = preds_x0[:, 0:1]
        u_x1 = preds_x1[:, 0:1]
        u_0y = preds_0y[:, 0:1]
        u_00 = preds_00[:, 0:1]
        u_01 = preds_01[:, 0:1]
        inlet_term = (6*(y-jnp.square(y))) #/ S_0y_hat
        u_final = (
            u_xy + inlet_term + y*(u_01-u_x1) + (1-y)*(u_00-u_x0) - u_0y
        )

        v_xy = preds_xy[:, 1:2]
        v_x0 = preds_x0[:, 1:2]
        v_x1 = preds_x1[:, 1:2]
        v_0y = preds_0y[:, 1:2]
        v_00 = preds_00[:, 1:2]
        v_01 = preds_01[:, 1:2]
        v_final = (
            v_xy + y*(v_01-v_x1) + (1-y)*(v_00-v_x0) - v_0y
        )

        p_xy = preds_xy[:, 2:3]
        p_1y = preds_1y[:, 2:3]
        p_final = p_xy - p_1y

        return jnp.hstack([u_final, v_final, p_final])

class TwoHeadedPhiPINN(nnx.Module):
    def __init__(self, layers: list[int], rngs: nnx.Rngs, activation:str="tanh"):
        self.num_layers = len(layers) - 1
        if activation not in ACTIVATION_FUNCTIONS:
            raise ValueError(f"Activation '{activation}' not supported. Choose from {list(ACTIVATION_FUNCTIONS.keys())}")
        self.activation_fn = ACTIVATION_FUNCTIONS[activation]
        
        kernel_init = nnx.initializers.xavier_uniform()

        for i in range(self.num_layers-1):
            d_in, d_out = layers[i], layers[i+1]
            bound = 1.0 / jnp.sqrt(d_in)
            setattr(self, f"layer_{i}", nnx.Linear(
                d_in, d_out, rngs=rngs, kernel_init=kernel_init, bias_init=pytorch_like_bias_init(bound)
            ))

        final_hidden_dim = layers[-2]
        bound = 1.0 / jnp.sqrt(final_hidden_dim)
        
        # Head 1: Predicts [u, v, p]
        self.head_uvp = nnx.Linear(
            final_hidden_dim, 3, rngs=rngs, kernel_init=kernel_init, bias_init=pytorch_like_bias_init(bound)
        )
        # Head 2: Predicts [phi1, phi2, phi3, phi4]
        self.head_phi = nnx.Linear(
            final_hidden_dim, 4, rngs=rngs, kernel_init=kernel_init, bias_init=pytorch_like_bias_init(bound)
        )

    def __call__(self, xy, use_fast_math=False):
        matmul_precision = "default" if use_fast_math else "highest"

        with jax.default_matmul_precision(matmul_precision):
            z = xy
            for i in range(self.num_layers - 1):
                layer = getattr(self, f"layer_{i}")
                z = layer(z)
                z = self.activation_fn(z)

            uvp = self.head_uvp(z)
            phi = self.head_phi(z)

            z = jnp.hstack([uvp, phi])

        # [Batch, 7]
        return z

MODELS = {
    "pinn": JaxPINN,
    "xy": xyPINN,
    "phi": JaxPINN,
    "tfc": tfcPINN
}

class FixedWeight(nnx.Variable): pass

class LossWeights(nnx.Module):
    def __init__(self, phi_weights=False, xpinn_weights=False):
        self.phi_weights = phi_weights
        self.xpinn_weights = xpinn_weights
        self.navierx = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.naviery = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.cont = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.inlet = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.outlet = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.wall1 = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.wall2 = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
        self.obst = nnx.Param(jnp.array(1.0, dtype=jnp.float32))

        if phi_weights:
            self.phi1 = nnx.Param(jnp.array(10.0, dtype=jnp.float32))
            self.phi2 = nnx.Param(jnp.array(10.0, dtype=jnp.float32))
            self.phi3 = nnx.Param(jnp.array(10.0, dtype=jnp.float32))
            self.phi4 = nnx.Param(jnp.array(10.0, dtype=jnp.float32))

        if xpinn_weights:
            self.int_avg = nnx.Param(jnp.array(1.0, dtype=jnp.float32))
            self.int_res = nnx.Param(jnp.array(1.0, dtype=jnp.float32))

def create_derivative_fn():
    def compute_derivatives(model, xy_single, use_fast_math):
        # Closure for a single (x, y) point
        def f(xy):
            return model(xy[None, :], use_fast_math=use_fast_math)[0]
        
        # Tangent vectors (directions)
        dir_x = jnp.array([1.0, 0.0], dtype=jnp.float32)
        dir_y = jnp.array([0.0, 1.0], dtype=jnp.float32)

        # First derivatives
        pred, df_dx = jax.jvp(f, (xy_single,), (dir_x,))
        _, df_dy = jax.jvp(f, (xy_single,), (dir_y,))

        u, v, p = pred[0], pred[1], pred[2]
        u_x, v_x, p_x = df_dx[0], df_dx[1], df_dx[2]
        u_y, v_y, p_y = df_dy[0], df_dy[1], df_dy[2]

        def get_df_dx(xy):
            _, df = jax.jvp(f, (xy,), (dir_x,))
            return df
        
        def get_df_dy(xy):
            _, df = jax.jvp(f, (xy,), (dir_y,))
            return df

        # Second derivatives
        _, d2f_dx2 = jax.jvp(get_df_dx, (xy_single,), (dir_x,))
        _, d2f_dy2 = jax.jvp(get_df_dy, (xy_single,), (dir_y,))

        u_xx, v_xx = d2f_dx2[0], d2f_dx2[1]
        u_yy, v_yy = d2f_dy2[0], d2f_dy2[1]

        return u, v, p, u_x, u_y, v_x, v_y, p_x, p_y, u_xx, u_yy, v_xx, v_yy

    return jax.vmap(compute_derivatives, in_axes=(None, 0, None))

# =====[ Saving Data Utilities ]===== #

def save_data(data: DomainData, save_dir, filename="data"):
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
        "obst_data": np.array(data.obst_data)
    }
    np.savez(f"{save_dir}/{filename}.npz", **to_save)
    print("Data saved!")

    return to_save

def save_weights(weights: LossWeights, save_dir, filename="weights"):
    to_save = {
        "navierx": np.array(weights.navierx.value),
        "naviery": np.array(weights.naviery.value),
        "cont": np.array(weights.cont.value),
        "inlet": np.array(weights.inlet.value),
        "outlet": np.array(weights.outlet.value),
        "wall1": np.array(weights.wall1.value),
        "wall2": np.array(weights.wall2.value),
        "obst": np.array(weights.obst.value)
    }

    if weights.phi_weights:
        to_save["phi1"] = np.array(weights.phi1.value)
        to_save["phi2"] = np.array(weights.phi2.value)
        to_save["phi3"] = np.array(weights.phi3.value)
        to_save["phi4"] = np.array(weights.phi4.value)

    if weights.xpinn_weights:
        to_save["int_avg"] = np.array(weights.int_avg.value)
        to_save["int_res"] = np.array(weights.int_res.value)

    np.savez(f"{save_dir}/{filename}.npz", **to_save)
    print("Weights saved!")
    print(to_save)

    return to_save

def save_model(model, save_dir, name, checkpointer):
    _, state = nnx.split(model)
    checkpointer.save(os.path.join(save_dir, name), state)
    checkpointer.wait_until_finished()
    print("Model state saved!")
