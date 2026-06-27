# Main code taken from: https://github.com/giorgozzzz/Application-of-Physics-Informed-Neural-Networks-PINNs-in-Transport-Phenomena/

import os
import nvtx
import torch
import argparse
import numpy as np
import pandas as pd
import torch.nn as nn
import matplotlib.pyplot as plt

from datetime import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class for forward PINN
class obstacle_flow(nn.Module):
    def __init__(self, rho=1.23, mu=1.78e-5, Re=10):
        self.rho = rho
        self.mu = mu
        self.Re = Re

        super(obstacle_flow, self).__init__()
        self.hidden_layer1 = nn.Linear(2, 60)
        self.hidden_layer2 = nn.Linear(60, 60)
        self.hidden_layer3 = nn.Linear(60, 60)
        self.hidden_layer4 = nn.Linear(60, 60)
        self.hidden_layer5 = nn.Linear(60, 60)
        self.hidden_layer6 = nn.Linear(60, 60)
        self.hidden_layer7 = nn.Linear(60, 60)
        self.hidden_layer8 = nn.Linear(60, 60)
        self.output_layer = nn.Linear(60, 3)

        self._initialize_weights()

        # Loss balancing weights
        self.w_navierx = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_naviery = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_cont = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_inlet = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_outlet = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_wall1 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_wall2 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.w_wall3 = nn.Parameter(torch.tensor(1.0, requires_grad=True))

    # Glorot initialization
    def _initialize_weights(self):
        # Apply Xavier initialization to each layer
        for layer in [self.hidden_layer1, self.hidden_layer2, self.hidden_layer3, self.hidden_layer4,
                      self.hidden_layer5,
                      self.hidden_layer6, self.hidden_layer7, self.hidden_layer8, self.output_layer]:
            nn.init.xavier_uniform_(layer.weight)

    # Forward pass
    def forward(self, x, y):
        input_tensor = torch.cat((x, y), dim=1)

        x = torch.tanh(self.hidden_layer1(input_tensor))
        x = torch.tanh(self.hidden_layer2(x))
        x = torch.tanh(self.hidden_layer3(x))
        x = torch.tanh(self.hidden_layer4(x))
        x = torch.tanh(self.hidden_layer5(x))
        x = torch.tanh(self.hidden_layer6(x))
        x = torch.tanh(self.hidden_layer7(x))
        x = torch.tanh(self.hidden_layer8(x))
        x = self.output_layer(x)

        u = x[:, 0].reshape(-1, 1)
        v = x[:, 1].reshape(-1, 1)
        p = x[:, 2].reshape(-1, 1)

        return u, v, p

    # Separating loss balancing weights from main NN parameters - different optimizers will be applied to them
    def neural_net_params(self):
        return [param for name, param in self.named_parameters() if
                name not in ['w_navierx', 'w_naviery', 'w_cont', 'w_inlet', 'w_outlet', 'w_wall1', 'w_wall2',
                             'w_wall3']]

    # Navier-Stokes and continuity loss function terms
    def pde_loss(self, x_domain, y_domain):
        x_domain = x_domain.requires_grad_(True)
        y_domain = y_domain.requires_grad_(True)

        H = 1.0
        L = 3 * H
        R = 0.1 * H
        Umean = self.mu * self.Re / (2 * R * self.rho)
        Umax = 3 * Umean / 2

        # Compute NN solution
        u, v, p = self(x_domain, y_domain)

        # Computing derivatives with Automatic Differentiation (AD)
        u_x = torch.autograd.grad(u, x_domain, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_y = torch.autograd.grad(u, y_domain, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        v_x = torch.autograd.grad(v, x_domain, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        v_y = torch.autograd.grad(v, y_domain, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        p_x = torch.autograd.grad(p, x_domain, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        p_y = torch.autograd.grad(p, y_domain, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_domain, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y_domain, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
        v_xx = torch.autograd.grad(v_x, x_domain, grad_outputs=torch.ones_like(v_x), create_graph=True)[0]
        v_yy = torch.autograd.grad(v_y, y_domain, grad_outputs=torch.ones_like(v_y), create_graph=True)[0]

        # Residuals
        nav_stokes_x_res = torch.abs(((1 / 3) * u * u_x + v * u_y) + p_x / 3 - (u_xx / 9 + u_yy) / (5 * Re))  # Navier-Stokes, x-direction
        nav_stokes_y_res = torch.abs(((1 / 3) * u * v_x + v * v_y) + p_y - (v_xx / 9 + v_yy) / (5 * Re))  # Navier-Stokes, y-direction
        cont_res = torch.abs(u_x / 3 + v_y)  # Continuity equation

        # MSE Loss
        nav_stokes_x_loss = torch.mean(nav_stokes_x_res ** 2)
        nav_stokes_y_loss = torch.mean(nav_stokes_y_res ** 2)
        cont_loss = torch.mean(cont_res ** 2)

        return nav_stokes_x_loss, nav_stokes_y_loss, cont_loss, nav_stokes_x_res, nav_stokes_y_res, cont_res

    # Inlet boundary condition loss function terms
    def inlet_bound_loss(self, inlet_bound_data):
        # Prepare inlet boundary data
        x_inlet = inlet_bound_data[:, 0].view(-1, 1)
        y_inlet = inlet_bound_data[:, 1].view(-1, 1)
        u_inlet = inlet_bound_data[:, 2].view(-1, 1)

        # Compute NN boundary solution
        u_inlet_pred, v_inlet_pred, _ = self(x_inlet, y_inlet)

        # Compute boundary loss at x = 0
        inlet_bound_res = torch.abs((u_inlet_pred - u_inlet) + v_inlet_pred)
        inlet_bound_loss = torch.mean((u_inlet_pred - u_inlet) ** 2 + (v_inlet_pred ** 2))

        return inlet_bound_loss, inlet_bound_res

    # Outlet boundary condition loss function terms
    def outlet_bound_loss(self, outlet_bound_data):
        # Prepare outlet boundary data
        x_outlet = outlet_bound_data[:, 0].view(-1, 1)
        y_outlet = outlet_bound_data[:, 1].view(-1, 1)
        p_outlet = outlet_bound_data[:, 2].view(-1, 1)

        # Compute NN boundary solution
        _, _, p_outlet_pred = self(x_outlet, y_outlet)

        # Compute boundary loss at x = L
        outlet_bound_res = torch.abs(p_outlet_pred - p_outlet)
        outlet_bound_loss = torch.mean(outlet_bound_res ** 2)

        return outlet_bound_loss, outlet_bound_res

    # No-slip boundary condition loss term at walls and obstacle surface
    def wall_bound_loss(self, wall_bound_data):
        # Prepare wall boundary data
        x_wall = wall_bound_data[:, 0].view(-1, 1)
        y_wall = wall_bound_data[:, 1].view(-1, 1)
        v_wall = wall_bound_data[:, 2].view(-1, 1)

        # Compute NN boundary solution
        u_wall_pred, v_wall_pred, _ = self(x_wall, y_wall)

        # Compute boundary loss at r = R
        wall_bound_res = torch.abs(v_wall_pred - v_wall) + torch.abs(u_wall_pred - v_wall)
        wall_bound_loss = torch.mean((v_wall_pred - v_wall) ** 2 + (u_wall_pred - v_wall) ** 2)

        return wall_bound_loss, wall_bound_res

    # Total loss function
    def total_loss(self, x_domain, y_domain, inlet_bound_data, outlet_bound_data, wall1_bound_data, wall2_bound_data,
                   obst_wall_data):
        # with torch.cuda.nvtx.range("pde_loss"):
        with nvtx.annotate("pde_loss", color="orange"):
            nav_stokes_x_loss, nav_stokes_y_loss, cont_loss, _, _, _ = self.pde_loss(x_domain, y_domain)
        
        # with torch.cuda.nvtx.range("rest_loss"):
        with nvtx.annotate("rest_loss", color="yellow"):
            inlet_bound_loss, _ = self.inlet_bound_loss(inlet_bound_data)
            outlet_bound_loss, _ = self.outlet_bound_loss(outlet_bound_data)
            wall1_bound_loss, _ = self.wall_bound_loss(wall1_bound_data)
            wall2_bound_loss, _ = self.wall_bound_loss(wall2_bound_data)
            obst_wall_loss, _ = self.wall_bound_loss(obst_wall_data)

        # Compute total loss
        total_loss = self.w_navierx * nav_stokes_x_loss + self.w_naviery * nav_stokes_y_loss + self.w_cont * cont_loss + self.w_inlet * inlet_bound_loss + self.w_outlet * outlet_bound_loss + self.w_wall1 * wall1_bound_loss + self.w_wall2 * wall2_bound_loss + self.w_wall3 * obst_wall_loss
        non_weighted_loss = nav_stokes_x_loss + nav_stokes_y_loss + cont_loss + inlet_bound_loss + outlet_bound_loss + wall1_bound_loss + wall2_bound_loss + obst_wall_loss

        return total_loss, non_weighted_loss

# Functions to generate training data (collocation points, boundary condition data etc.)
def domain_gen(H, L, R, num_points):
    x0, y0 = H/3, H/2
    x_points = np.random.uniform(0.0, L, num_points).reshape(-1, 1)
    y_points = np.random.uniform(0.0, H, num_points).reshape(-1, 1)

    distances_squared = (x_points - x0) ** 2 + (y_points - y0) ** 2
    mask = distances_squared >= R ** 2

    x_points_new = x_points[mask]
    y_points_new = y_points[mask]

    return x_points_new, y_points_new
def obst_bound_gen(R, x0, y0, num_points):
    theta = np.linspace(0, 2 * np.pi, num_points)
    x_boundary = x0 + R * np.cos(theta)
    y_boundary = y0 + R * np.sin(theta)
    return x_boundary, y_boundary
def wall_data(y, num_points):
    x_wall = torch.FloatTensor(np.random.uniform(0.0, 1.0, num_points).reshape(-1, 1))
    y_wall = torch.full((num_points, 1), y, dtype=torch.float)
    u_wall = torch.zeros(num_points, 1, dtype=torch.float)
    wall_bound_data = torch.cat([x_wall, y_wall, u_wall], dim=1)

    return wall_bound_data
def inlet_data(num_inlet):
    x_inlet = np.zeros(num_inlet).reshape(-1, 1)
    y_inlet = np.linspace(0, H, num_inlet).reshape(-1, 1)
    u_inlet = 6*(y_inlet/H - (y_inlet/H)**2)
    x_inlet = (torch.FloatTensor(x_inlet))/L
    y_inlet = (torch.FloatTensor(y_inlet))/H
    u_inlet = (torch.FloatTensor(u_inlet))
    inlet_bound_data = torch.cat((x_inlet, y_inlet, u_inlet), dim=1)

    return inlet_bound_data
def outlet_data(num_outlet):
    x_outlet = torch.full((num_outlet, 1), 1.0, dtype=torch.float)
    y_outlet = torch.FloatTensor(np.linspace(0, 1.0, num_outlet).reshape(-1, 1))
    p_outlet = torch.zeros(num_outlet, 1, dtype=torch.float)
    outlet_bound_data = torch.cat([x_outlet, y_outlet, p_outlet], dim=1)

    return outlet_bound_data

# Functions utilizing the RAR-D method: They compute the residuals, the RAR-D PDF and then sample new training points
def sample_points(model, num_samples, H, L, R, k=3.0, c=0.0):
    a = 10000
    X, Y = domain_gen(H, L, R, a)
    X = X / L
    Y = Y / H
    X_tensor = (torch.FloatTensor(X).reshape(-1, 1)).to(device)
    Y_tensor = (torch.FloatTensor(Y).reshape(-1, 1)).to(device)
    X_tensor.requires_grad = True
    Y_tensor.requires_grad = True
    _, _, _, navx_res, navy_res, cont_res = model.pde_loss(X_tensor, Y_tensor)
    res = (navx_res + navy_res + cont_res).cpu().detach().numpy()
    res_k = res ** k
    err = res_k / np.mean(res_k) + c
    err_norm = err / np.sum(err)
    err_norm = err_norm.flatten()

    indices = np.random.choice(len(X), size=num_samples, replace=False, p=err_norm)
    x_new = torch.FloatTensor(X[indices]).reshape(-1, 1).to(device)
    y_new = torch.FloatTensor(Y[indices]).reshape(-1, 1).to(device)

    return x_new, y_new
def sample_bound_points(model, num_samples, y, k = 2.0, c=0.0):
    a = 10000
    walldata = wall_data(y, a).to(device)
    x_wall = walldata[:, 0].cpu().numpy()
    y_wall = walldata[:, 1].cpu().numpy()
    u_wall = walldata[:, 2].cpu().numpy()

    res = model.wall_bound_loss(walldata)[1].detach().cpu().numpy()
    res_k = res**k
    err = res_k/np.mean(res_k) + c
    err_norm = err/np.sum(err)
    err_norm = err_norm.flatten()

    indices = np.random.choice(len(x_wall), size=num_samples, replace=False,  p=err_norm)
    x_new = torch.FloatTensor(x_wall[indices]).reshape(-1, 1).to(device)
    y_new = torch.FloatTensor(y_wall[indices]).reshape(-1, 1).to(device)
    u_new = torch.FloatTensor(u_wall[indices]).reshape(-1, 1).to(device)

    walldata = torch.cat([x_new, y_new, u_new], dim=1)

    return walldata
def sample_inlet_points(model, num_samples, k = 2.0, c=0.0):
    a = 10000
    inletdata = inlet_data(a)
    inletdata = inletdata.to(device)
    x_inlet = inletdata[:, 0].cpu().numpy()
    y_inlet = inletdata[:, 1].cpu().numpy()
    u_inlet = inletdata[:, 2].cpu().numpy()

    res = model.inlet_bound_loss(inletdata)[1].detach().cpu().numpy()
    res_k = res**k
    err = res_k/np.mean(res_k) + c
    err_norm = err/np.sum(err)
    err_norm = err_norm.flatten()

    indices = np.random.choice(len(x_inlet), size=num_samples, replace=False,  p=err_norm)
    x_new = torch.FloatTensor(x_inlet[indices]).reshape(-1, 1).to(device)
    y_new = torch.FloatTensor(y_inlet[indices]).reshape(-1, 1).to(device)
    u_new = torch.FloatTensor(u_inlet[indices]).reshape(-1, 1).to(device)

    inletdata = torch.cat([x_new, y_new, u_new], dim=1)

    return inletdata
def sample_outlet_points(model, num_samples, k = 2.0, c=0.0):
    a = 10000
    outletdata = outlet_data(a)
    outletdata = outletdata.to(device)
    x_outlet = outletdata[:, 0].cpu().numpy()
    y_outlet = outletdata[:, 1].cpu().numpy()
    p_outlet = outletdata[:, 2].cpu().numpy()

    res = model.outlet_bound_loss(outletdata)[1].detach().cpu().numpy()
    res_k = res**k
    err = res_k/np.mean(res_k) + c
    err_norm = err/np.sum(err)
    err_norm = err_norm.flatten()

    indices = np.random.choice(len(x_outlet), size=num_samples, replace=False,  p=err_norm)
    x_new = torch.FloatTensor(x_outlet[indices]).reshape(-1, 1).to(device)
    y_new = torch.FloatTensor(y_outlet[indices]).reshape(-1, 1).to(device)
    p_new = torch.FloatTensor(p_outlet[indices]).reshape(-1, 1).to(device)

    outletdata = torch.cat([x_new, y_new, p_new], dim=1)

    return outletdata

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

def evaluate_l2_model(model, Re=10, device="cuda"):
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
            u_pinn, v_pinn, p_pinn = model(x_star, y_star)
            
        vel_mag_pinn = torch.sqrt(u_pinn**2 + v_pinn**2)

        error_vel = torch.linalg.norm(vel_mag_pinn - vel_mag_comsol) / torch.linalg.norm(vel_mag_comsol)
        error_p = torch.linalg.norm(p_pinn - p_comsol_star) / torch.linalg.norm(p_comsol_star)

        return error_vel.item(), error_p.item()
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

def evaluate_loss_model(model, ds_path="/home/users/nspyrop/flow_pinn/domain_decomposition/data/test-1_full.npz", 
                        Re=10, device="cuda"):
    data = np.load(ds_path)
    
    dom_data = torch.from_numpy(data["dom_data"]).float().to(device)
    in_data = torch.from_numpy(data["in_data"]).float().to(device)
    out_data = torch.from_numpy(data["out_data"]).float().to(device)
    w1_data = torch.from_numpy(data["w1_data"]).float().to(device)
    w2_data = torch.from_numpy(data["w2_data"]).float().to(device)
    obst_data = torch.from_numpy(data["obst_data"]).float().to(device)
    
    x_domain = dom_data[:, 0:1]
    y_domain = dom_data[:, 1:2]

    u_inlet = 6 * (in_data[:, 1:2] - in_data[:, 1:2]**2)
    in_data_full = torch.cat([in_data, u_inlet], dim=1)

    p_outlet = torch.zeros((out_data.shape[0], 1), dtype=torch.float32, device=device)
    out_data_full = torch.cat([out_data, p_outlet], dim=1)

    def append_zero_target(pts):
        zeros = torch.zeros((pts.shape[0], 1), dtype=torch.float32, device=device)
        return torch.cat([pts, zeros], dim=1)

    w1_data_full = append_zero_target(w1_data)
    w2_data_full = append_zero_target(w2_data)
    obst_data_full = append_zero_target(obst_data)

    with torch.enable_grad():
        nav_stokes_x_loss, nav_stokes_y_loss, cont_loss, _, _, _ = model.pde_loss(x_domain, y_domain)
        
    inlet_bound_loss, _ = model.inlet_bound_loss(in_data_full)
    outlet_bound_loss, _ = model.outlet_bound_loss(out_data_full)
    wall1_bound_loss, _ = model.wall_bound_loss(w1_data_full)
    wall2_bound_loss, _ = model.wall_bound_loss(w2_data_full)
    obst_wall_loss, _ = model.wall_bound_loss(obst_data_full)

    navx = nav_stokes_x_loss.item()
    navy = nav_stokes_y_loss.item()
    cont = cont_loss.item()
    pde = navx + navy + cont
    
    inlet = inlet_bound_loss.item()
    outlet = outlet_bound_loss.item()
    w1 = wall1_bound_loss.item()
    w2 = wall2_bound_loss.item()
    obst = obst_wall_loss.item()
    
    total = pde + inlet + outlet + w1 + w2 + obst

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
        Total (Unw) Loss: {total:12.6e}
        ==============================
        """)
    )

# Driver code
if __name__ == "__main__":
    torch.cuda.reset_peak_memory_stats(device)

    RANDOM_SEED = 42
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(timestamp, exist_ok=True)
    print(f"Directory '{timestamp}' created.")
    save_dir = f"{timestamp}"

    # Training Data
    H = 1.0
    L = 3*H
    R = 0.1*H
    rho = 1.23
    mu = 1.78e-5
    x0, y0 = H/3, H/2
    Re = 10
    # Domain Points
    num_dom = 40000 #25000
    x_domain, y_domain = domain_gen(H, L, R, num_dom)
    x_domain = ((torch.FloatTensor(x_domain).reshape(-1, 1))/L).to(device)
    y_domain = ((torch.FloatTensor(y_domain).reshape(-1, 1))/H).to(device)

    RARD_FREQUENCY = 2000 #6000
    RARD_DOM_POINTS = 350 #1500

    # Inlet Points
    num_inlet = 1500
    inlet_bound_data = inlet_data(num_inlet).to(device)

    # Outlet Points
    outlet_bound_data = outlet_data(num_inlet).to(device)

    # Upper Wall Points (Wall 1)
    num_wall = 500
    wall1_bound_data = wall_data(1.0, num_wall).to(device)

    # Lower Wall Points (Wall 2)
    wall2_bound_data = wall_data(0.0, num_wall).to(device)

    # Obstacle Wall Points
    x_obst, y_obst = obst_bound_gen(R, x0, y0, 100)
    x_obst = ((torch.FloatTensor(x_obst).reshape(-1, 1))/L).to(device)
    y_obst = ((torch.FloatTensor(y_obst).reshape(-1, 1))/H).to(device)
    u_obst = (torch.zeros(100, 1, dtype=torch.float)).to(device)
    obst_wall_data = torch.cat([x_obst, y_obst, u_obst], dim=1)

    model = obstacle_flow().to(device)  # PINN model initialization
    loss_history = list(np.random.rand(100))

    adam_w_history = []
    adam_nw_history = []
    lbfgs_w_history = []
    lbfgs_nw_history = []

    w_navierx_history = []
    w_naviery_history = []
    w_cont_history = []
    w_inlet_history = []
    w_outlet_history = []
    w_wall1_history = []
    w_wall2_history = []
    w_wall3_history = []
    weight_epochs = []

    if args.test:
        epochs = 100
        LBFGS_iterations = 50
    else:
        epochs = 20 if args.nsys else 35000  # Total epochs with Adam optimizer
        LBFGS_iterations = 20 if args.nsys else 1000  # Final LBFGS iterations

    # Optimizers
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer_nn = torch.optim.Adam(model.neural_net_params(), lr=1e-3)   # Adam optimizer for network weights and biases

    # Optmizers for loss balancing weights
    opt_w_navierx = torch.optim.Adam([model.w_navierx], lr=1.0, maximize=True)
    opt_w_naviery = torch.optim.Adam([model.w_naviery], lr=1.0, maximize=True)
    opt_w_cont = torch.optim.Adam([model.w_cont], lr=1.0, maximize=True)
    opt_w_inlet = torch.optim.Adam([model.w_inlet], lr=1.0, maximize=True)
    opt_w_outlet = torch.optim.Adam([model.w_outlet], lr=1.0, maximize=True)
    opt_w_wall1 = torch.optim.Adam([model.w_wall1], lr=1.0, maximize=True)
    opt_w_wall2 = torch.optim.Adam([model.w_wall2], lr=1.0, maximize=True)
    opt_w_wall3 = torch.optim.Adam([model.w_wall3], lr=1.0, maximize=True)

    # L-BFGS optimizer
    optimizer_lbfgs = torch.optim.LBFGS(
        list(model.neural_net_params()),
        lr=1.0,
        max_iter=20,
        tolerance_grad=1e-9,
        tolerance_change=1e-9,
        history_size=10
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        # with torch.cuda.nvtx.range("loss_lbfgs"):
        with nvtx.annotate("loss_lbfgs"):
            loss, _ = model.total_loss(x_domain, y_domain, inlet_bound_data, outlet_bound_data, wall1_bound_data,
                                    wall2_bound_data, obst_wall_data)
        # with torch.cuda.nvtx.range("backward_lbfgs"):
        with nvtx.annotate("backward_lbfgs"):
            loss.backward()
        return loss


    with cuda_timer("Adam Training"):
        torch.cuda.synchronize() 
        # torch.cuda.nvtx.range_push("adam_tkraining")

        with nvtx.annotate("adam_training"):
            for epoch in range(epochs):
                with nvtx.annotate("epoch", color="cyan"):
                    # with torch.cuda.nvtx.range("total_loss"):
                    with nvtx.annotate("total_loss", color="rapids"):
                        loss, non_w_loss = model.total_loss(x_domain, y_domain, inlet_bound_data, outlet_bound_data, wall1_bound_data,
                                                            wall2_bound_data, obst_wall_data)
                    loss_history = np.append(loss_history, loss.detach().cpu().numpy())

                    adam_w_history.append(loss.item())
                    adam_nw_history.append(non_w_loss.item())

                    optimizer_nn.zero_grad()
                    opt_w_navierx.zero_grad()
                    opt_w_naviery.zero_grad()
                    opt_w_cont.zero_grad()
                    opt_w_inlet.zero_grad()
                    opt_w_outlet.zero_grad()
                    opt_w_wall1.zero_grad()
                    opt_w_wall2.zero_grad()
                    opt_w_wall3.zero_grad()

                    # with torch.cuda.nvtx.range("backward_loss"):
                    with nvtx.annotate("backward_loss", color="red"):
                        loss.backward()  # Computes Loss gradient w.r.t. all NN parameters with backpropagation


                    # with torch.cuda.nvtx.range("step_adam"):
                    with nvtx.annotate("step_adam", color="green"):
                        optimizer_nn.step()  # Update NN weights and biases

                    # Update loss balancing weights with the condition that loss is decreasing
                    if loss_history[-1] < loss_history[-2] and loss_history[-2] < loss_history[-3] and loss_history[-1] < \
                                loss_history[-10]:
                            # Dynamic Weighting
                            opt_w_navierx.step()
                            opt_w_naviery.step()
                            opt_w_cont.step()
                            opt_w_inlet.step()
                            opt_w_outlet.step()
                            opt_w_wall1.step()
                            opt_w_wall2.step()
                            opt_w_wall3.step()

                            weight_epochs = np.append(weight_epochs, epoch)
                            w_navierx_history.append(model.w_navierx.item())
                            w_naviery_history.append(model.w_naviery.item())
                            w_cont_history.append(model.w_cont.item())
                            w_inlet_history.append(model.w_inlet.item())
                            w_outlet_history.append(model.w_outlet.item())
                            w_wall1_history.append(model.w_wall1.item())
                            w_wall2_history.append(model.w_wall2.item())
                            w_wall3_history.append(model.w_wall3.item())

                    if (epoch+1)%1000 == 0:
                            print(f'Adam iteration {epoch+1}: Non weighted loss = {non_w_loss.item()}, Weighted loss = {loss.item()}')

                    # RAR-D implimentation: New training points are sampled and added
                    if epoch % RARD_FREQUENCY == 0 and epoch != 0:
                        # New points are sampled
                        x_new, y_new = sample_points(model, RARD_DOM_POINTS, H, L, R, 2, 0)
                        wall1_new = sample_bound_points(model, 7, 1.0)
                        wall2_new = sample_bound_points(model, 7, 0.0)
                        inlet_new = sample_inlet_points(model, 10)
                        outlet_new = sample_outlet_points(model, 10)

                        # Plot for visualization of new points sampled
                        plt.figure(figsize=(10, 10 / 3))
                        plt.scatter(x_domain.detach().cpu().numpy(), y_domain.detach().cpu().numpy(), s=0.4)
                        plt.scatter(x_new.detach().cpu().numpy(), y_new.detach().cpu().numpy(), color='red', s=0.6)
                        plt.scatter(x_obst.detach().cpu().numpy(), y_obst.detach().cpu().numpy(), s=1)
                        plt.scatter(wall1_new[:, 0].detach().cpu().numpy(), wall1_new[:, 1].detach().cpu().numpy(), color='red', s=0.8)
                        plt.scatter(wall2_new[:, 0].detach().cpu().numpy(), wall2_new[:, 1].detach().cpu().numpy(), color='red', s=0.8)
                        plt.scatter(inlet_new[:, 0].detach().cpu().numpy(), inlet_new[:, 1].detach().cpu().numpy(), color='red', s=0.8)
                        plt.savefig(f"{save_dir}/rard_plot_{epoch}.png")

                        # New points are added to the dataset
                        x_domain = torch.cat((x_domain, x_new), dim=0)
                        y_domain = torch.cat((y_domain, y_new), dim=0)
                        wall1_bound_data = torch.cat((wall1_bound_data, wall1_new), dim=0)
                        wall2_bound_data = torch.cat((wall2_bound_data, wall2_new), dim=0)
                        inlet_bound_data = torch.cat((inlet_bound_data, inlet_new), dim=0)
                        outlet_bound_data = torch.cat((outlet_bound_data, outlet_new), dim=0)

        torch.cuda.synchronize()
        # torch.cuda.nvtx.range_pop()

    if not args.nsys:
        print("Adam checkpoint...")
        torch.save(model.state_dict(), f"{save_dir}/modelstate_adam")
        data_dir = f"{save_dir}/data"
        os.makedirs(data_dir, exist_ok=True)
        np.save(f"{data_dir}/x_domain.npy", x_domain.detach().cpu().numpy())
        np.save(f"{data_dir}/y_domain.npy", y_domain.detach().cpu().numpy())
        np.save(f"{data_dir}/inlet_bound_data.npy", inlet_bound_data.detach().cpu().numpy())
        np.save(f"{data_dir}/outlet_bound_data.npy", outlet_bound_data.detach().cpu().numpy())
        np.save(f"{data_dir}/wall1_bound_data.npy", wall1_bound_data.detach().cpu().numpy())
        np.save(f"{data_dir}/wall2_bound_data.npy", wall2_bound_data.detach().cpu().numpy())
        np.save(f"{data_dir}/obst_wall_data.npy", obst_wall_data.detach().cpu().numpy())

    # Switch to LBFGS optimizer for the final 1000 iterations
    print("Switching to LBFGS optimizer...")

    with cuda_timer("LBFGS Training"):
        torch.cuda.synchronize()
        # torch.cuda.nvtx.range_push("lbfgs_train")

        with nvtx.annotate("lbfgs_train"):
            for iteration in range(LBFGS_iterations):
                # with torch.cuda.nvtx.range("step_lbfgs"):
                with nvtx.annotate("step_lbfgs"):
                    optimizer_lbfgs.step(closure)

                loss, non_w_loss = model.total_loss(x_domain, y_domain, inlet_bound_data, outlet_bound_data, wall1_bound_data,
                                                    wall2_bound_data, obst_wall_data)
                loss_history = np.append(loss_history, loss.detach().cpu().numpy())

                lbfgs_w_history.append(loss.item())
                lbfgs_nw_history.append(non_w_loss.item())

                if (iteration+1) % 100 == 0:
                    print(f"LBFGS iteration {iteration+1}: Non weighted Loss = {non_w_loss.item()}, Weighted Loss= {loss.item()}")
                
        torch.cuda.synchronize()
        # torch.cuda.nvtx.range_pop()


    peak_vram_bytes = torch.cuda.max_memory_allocated(device)
    peak_vram_gb = peak_vram_bytes / (1024 ** 3)
    print(f"\n\nPeak VRAM Allocated: {peak_vram_gb:.3f} GB\n\n")

    if not args.nsys:
        torch.save(model.state_dict(), f"{save_dir}/modelstate_final")

        # Save training history information in .csv
        df_weights = pd.DataFrame(
            {
                'epochs': weight_epochs, 'w_navierx': w_navierx_history, 'w_naviery': w_naviery_history, 'w_cont': w_cont_history,
                'w_wall1': w_wall1_history, 'w_wall2': w_wall2_history, 'w_wall3': w_wall3_history, 'w_inlet': w_inlet_history,
                'w_outlet': w_outlet_history
            }
        )
        df_weights.to_csv(f"{save_dir}/weight_history.csv", index=False)

        loss_dict = {
            "w_loss_adam": np.array(adam_w_history),
            "nw_loss_adam": np.array(adam_nw_history),
            "w_loss_lbfgs": np.array(lbfgs_w_history),
            "nw_loss_lbfgs": np.array(lbfgs_nw_history)
        }
        np.savez(f"{save_dir}/loss.npz", **loss_dict)
        print("Saved loss history.")

        evaluate_loss_model(model)
        evaluate_l2_model(model)
    