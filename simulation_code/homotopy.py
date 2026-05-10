from __future__ import annotations
import casadi as ca
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches


v_M = 1.2
v_P = 1.0
v_E = 0.5
r_P = 5.0
r_U = 3.0

T_min, T_max = 1e-3, 100.0
eps_u  = 1e-7
eps_du = 1e-7

# 初始状态
X0 = np.array([23.0, 24.0, 1.0])


# x=[rho, xe, ye], u=[alpha, delta]
def f_dyn(x, u):
    rho, xe, ye = x[0], x[1], x[2]
    alpha, delta = u[0], u[1]
    drho = v_M*ca.cos(delta) - v_P
    dxe  = v_E*ca.cos(alpha) - v_P + (v_M*ca.sin(delta)/rho)*ye
    dye  = v_E*ca.sin(alpha) - (v_M*ca.sin(delta)/rho)*xe
    return ca.vertcat(drho, dxe, dye)

def S_path(x):
    rho, xe, ye = x[0], x[1], x[2]
    return 0.5*((xe - rho)**2 + ye**2 - r_U**2)

def Phi_term(x):
    xe, ye = x[1], x[2]
    return 0.5*(xe**2 + ye**2 - r_P**2)

def H_hamiltonian(x, u, lam):
    return 1.0 + ca.dot(lam, f_dyn(x, u))  # L=1（最大化时间）


x_sym   = ca.SX.sym('x_state', 3)
u_sym   = ca.SX.sym('u_ctrl',  2)
lam_sym = ca.SX.sym('lam',     3)
f_fun = ca.Function('f_fun', [x_sym, u_sym], [f_dyn(x_sym, u_sym)])
H_fun = ca.Function('H_fun', [x_sym, u_sym, lam_sym], [H_hamiltonian(x_sym, u_sym, lam_sym)])

class Tracker:
    def __init__(self, opti: ca.Opti):
        self.opti = opti
        self.blocks = []
        self.total  = 0
    def add(self, expr, name, kind, k=None):
        expr = ca.vec(expr)
        if kind == 'eq':
            self.opti.subject_to(expr == 0)
        elif kind == 'ineq':
            self.opti.subject_to(expr <= 0)
        else:
            raise ValueError('kind must be eq/ineq')
        sz = int(expr.numel())
        self.blocks.append({'name': name, 'kind': kind, 'k': k,
                            'size': sz, 'offset': self.total})
        self.total += sz
    def slice_vals(self, lam_g, name):
        out = []
        for b in self.blocks:
            if b['name'] == name:
                off, sz = b['offset'], b['size']
                out.append(lam_g[off:off+sz])
        return out

def build_and_solve(N:int,
                    init_guess:dict|None=None,
                    T_init:float|None=None,
                    print_level:int=4):

    opti = ca.Opti()
    Xk   = opti.variable(3, N+1)
    Uk   = opti.variable(2, N+1)
    Xm   = opti.variable(3, N)
    Um   = opti.variable(2, N)
    T    = opti.variable()

    h = T / N
    tracker = Tracker(opti)

    # 初值约束
    tracker.add(Xk[:,0] - X0, name='init_x', kind='eq', k=0)

    # 控制边界
    pi = math.pi
    tracker.add(Uk[0,:] -  pi, name='ub_alpha_nodes', kind='ineq')
    tracker.add(-pi - Uk[0,:], name='lb_alpha_nodes', kind='ineq')
    tracker.add(Uk[1,:] -  pi, name='ub_delta_nodes', kind='ineq')
    tracker.add(-pi - Uk[1,:], name='lb_delta_nodes', kind='ineq')
    tracker.add(Um[0,:] -  pi, name='ub_alpha_mids',  kind='ineq')
    tracker.add(-pi - Um[0,:], name='lb_alpha_mids',  kind='ineq')
    tracker.add(Um[1,:] -  pi, name='ub_delta_mids',  kind='ineq')
    tracker.add(-pi - Um[1,:], name='lb_delta_mids',  kind='ineq')

    # 终端等式
    tracker.add(Phi_term(Xk[:,-1]), name='term_Phi', kind='eq', k=N)


    for k in range(N):
        xk, xkp1 = Xk[:,k], Xk[:,k+1]
        uk, ukp1 = Uk[:,k], Uk[:,k+1]
        xm, um   = Xm[:,k], Um[:,k]

        fk   = f_dyn(xk,   uk)
        fkp1 = f_dyn(xkp1, ukp1)
        fm   = f_dyn(xm,   um)

        defect_end = xkp1 - xk - (h/6.0)*(fk + 4*fm + fkp1)
        defect_mid = xm   - 0.5*(xk + xkp1) - (h/8.0)*(fk - fkp1)
        tracker.add(defect_end, name='dyn_def_end', kind='eq', k=k)
        tracker.add(defect_mid, name='dyn_def_mid', kind='eq', k=k)

        tracker.add(S_path(xk), name='path_node', kind='ineq', k=k)
        tracker.add(S_path(xm), name='path_mid',  kind='ineq', k=k)


    tracker.add(-Xk[0,:], name='lb_rho_nodes', kind='ineq')
    tracker.add(-Xm[0,:], name='lb_rho_mids',  kind='ineq')

    # 目标
    J = -T
    opti.minimize(J)

    # T 范围
    tracker.add(T - T_max, name='ub_T', kind='ineq')
    tracker.add(T_min - T, name='lb_T', kind='ineq')

    # 初值猜测
    if T_init is None: T_init = 50
    opti.set_initial(T, T_init)

    if init_guess is None:
        rho_guess = np.linspace(X0[0], 4.0, N+1)
        xe_guess  = np.linspace(X0[1],  4.0, N+1)
        ye_guess  = np.linspace(X0[2], -3.0, N+1)
        Xk_guess  = np.vstack([rho_guess, xe_guess, ye_guess])
        opti.set_initial(Xk, Xk_guess)
        opti.set_initial(Xm, 0.5*(Xk_guess[:,:-1] + Xk_guess[:,1:]))

        alpha_guess_nodes = np.linspace(0.02, -0.65, N+1)
        delta_guess_nodes = np.linspace(0, 0, N+1)
        Uk_guess = np.vstack([alpha_guess_nodes, delta_guess_nodes])
        opti.set_initial(Uk, Uk_guess)
        opti.set_initial(Um, 0.5*(Uk_guess[:,:-1] + Uk_guess[:,1:]))
    else:
        opti.set_initial(Xk, init_guess['Xk'])
        opti.set_initial(Uk, init_guess['Uk'])
        opti.set_initial(Xm, init_guess['Xm'])
        opti.set_initial(Um, init_guess['Um'])

    # 求解器
    opts = {
        'ipopt.print_level': print_level,
        'ipopt.tol': 1e-6,
        'ipopt.acceptable_tol': 1e-5,
        'ipopt.linear_solver': 'mumps',
        'print_time': True,
    }
    opti.solver('ipopt', opts)
    sol = opti.solve()

    # 导出解
    Tk     = float(sol.value(T))
    Xk_opt = sol.value(Xk)
    Uk_opt = sol.value(Uk)
    Xm_opt = sol.value(Xm)
    Um_opt = sol.value(Um)
    lam_g  = sol.value(opti.lam_g)

    print(f"N={N:4d}: 终端时间 t_c = {Tk:.6f} s")

    return {'T':Tk, 'Xk':Xk_opt, 'Uk':Uk_opt, 'Xm':Xm_opt, 'Um':Um_opt,
            'lam_g':lam_g, 'tracker':tracker}

def interpolate_guess(sol_prev:dict, N_new:int):
    N_old = sol_prev['Xk'].shape[1]-1
    s_old = np.linspace(0.0, 1.0, N_old+1)
    s_new = np.linspace(0.0, 1.0, N_new+1)

    def interp_nodes(arr_old):  # (dim, N_old+1) -> (dim, N_new+1)
        dim = arr_old.shape[0]
        out = np.zeros((dim, N_new+1))
        for i in range(dim):
            out[i,:] = np.interp(s_new, s_old, arr_old[i,:])
        return out

    Xk_new = interp_nodes(sol_prev['Xk'])
    Uk_new = interp_nodes(sol_prev['Uk'])
    Xm_new = 0.5*(Xk_new[:,:-1] + Xk_new[:,1:])
    Um_new = 0.5*(Uk_new[:,:-1] + Uk_new[:,1:])

    return {'Xk':Xk_new, 'Uk':Uk_new, 'Xm':Xm_new, 'Um':Um_new}, sol_prev['T']

def extract_costate_mid_nodes(sol:dict):
    N = sol['Xk'].shape[1]-1
    lam_g = sol['lam_g']
    tracker = sol['tracker']

    mid_blocks = tracker.slice_vals(lam_g, name='dyn_def_mid')   
    lam_def_mid = np.zeros((3, N))
    for k, blk in enumerate(mid_blocks):
        lam_def_mid[:, k] = np.array(blk).reshape(-1)

    lambda_mid  = -lam_def_mid.copy()
    lambda_node = np.zeros((3, N+1))
    lambda_node[:,1:-1] = 0.5*(lambda_mid[:,:-1] + lambda_mid[:,1:])
    lambda_node[:,0]    = lambda_mid[:,0]
    lambda_node[:,-1]   = lambda_mid[:,-1]

    Xk_opt = sol['Xk']; Uk_opt = sol['Uk']
    fT = np.array(f_fun(Xk_opt[:,-1], Uk_opt[:,-1])).reshape(-1)
    grad_c = float(np.dot(fT, lambda_node[:,-1])) if np.linalg.norm(lambda_node[:,-1])>0 else 1.0
    def Hf(c):
        return float(H_fun(Xk_opt[:,-1], Uk_opt[:,-1], c*lambda_node[:,-1]))
    c = 1.0
    for _ in range(6):
        Hval = Hf(c)
        if abs(grad_c) < 1e-12: break
        c -= Hval/grad_c

    return c*lambda_node

def plot_all(sol:dict, lambda_node:np.ndarray, title_prefix:str=""):
    Tk = sol['T']; Xk_opt, Uk_opt = sol['Xk'], sol['Uk']
    N  = Xk_opt.shape[1]-1
    t_nodes = np.linspace(0.0, Tk, N+1)

    alpha_nodes = Uk_opt[0,:]
    delta_nodes = Uk_opt[1,:]
    rho_nodes   = Xk_opt[0,:]
    xe_nodes    = Xk_opt[1,:]
    ye_nodes    = Xk_opt[2,:]

    d_PE = np.sqrt(xe_nodes**2 + ye_nodes**2)
    d_ME = np.sqrt((xe_nodes - rho_nodes)**2 + ye_nodes**2)

    omega_nodes = v_M * np.sin(delta_nodes) / rho_nodes
    theta = np.zeros(N+1)
    for k in range(N):
        dt = t_nodes[k+1] - t_nodes[k]
        theta[k+1] = theta[k] + 0.5*dt*(omega_nodes[k] + omega_nodes[k+1])

    Px = np.zeros(N+1); Py = np.zeros(N+1)
    for k in range(N):
        dt = t_nodes[k+1] - t_nodes[k]
        cx0, sx0 = np.cos(theta[k]),   np.sin(theta[k])
        cx1, sx1 = np.cos(theta[k+1]), np.sin(theta[k+1])
        Px[k+1] = Px[k] + 0.5*dt*v_P*(cx0 + cx1)
        Py[k+1] = Py[k] + 0.5*dt*v_P*(sx0 + sx1)

    Ex = Px + ( np.cos(theta)*xe_nodes - np.sin(theta)*ye_nodes )
    Ey = Py + ( np.sin(theta)*xe_nodes + np.cos(theta)*ye_nodes )
    Mx = Px + ( np.cos(theta)*rho_nodes )
    My = Py + ( np.sin(theta)*rho_nodes )

    # 协态
    fig1, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axs[0].plot(t_nodes, lambda_node[0,:]); axs[0].set_ylabel(r"$\lambda_\rho$"); axs[0].grid(True, alpha=0.3)
    axs[1].plot(t_nodes, lambda_node[1,:]); axs[1].set_ylabel(r"$\lambda_x$");    axs[1].grid(True, alpha=0.3)
    axs[2].plot(t_nodes, lambda_node[2,:]); axs[2].set_ylabel(r"$\lambda_y$");    axs[2].set_xlabel("time [s]"); axs[2].grid(True, alpha=0.3)
    if title_prefix: fig1.suptitle(title_prefix + " — Costates", y=0.98)
    plt.tight_layout()

    # 控制
    fig2, axs2 = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs2[0].plot(t_nodes, alpha_nodes); axs2[0].set_ylabel(r"$\alpha$ [rad]"); axs2[0].grid(True, alpha=0.3)
    axs2[1].plot(t_nodes, delta_nodes); axs2[1].set_ylabel(r"$\delta$ [rad]"); axs2[1].set_xlabel("t"); axs2[1].grid(True, alpha=0.3)
    plt.tight_layout()

    # 状态
    fig3, axs3 = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axs3[0].plot(t_nodes, rho_nodes); axs3[0].set_ylabel(r"$\rho$")
    axs3[1].plot(t_nodes, xe_nodes);  axs3[1].set_ylabel(r"$x_e$")
    axs3[2].plot(t_nodes, ye_nodes);  axs3[2].set_ylabel(r"$y_e$"); axs3[2].set_xlabel("t")
    for ax in axs3: ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 距离
    fig4, ax4 = plt.subplots(1, 1, figsize=(8, 4.5))
    ax4.plot(t_nodes, d_PE, label=r"$d_{PE}$")
    ax4.plot(t_nodes, d_ME, label=r"$d_{ME}$")
    ax4.axhline(r_P, linestyle='--', alpha=0.5, label=r"$r_P$")
    ax4.axhline(r_U, linestyle='--', alpha=0.5, label=r"$r_U$")
    ax4.set_xlabel("t")
    ax4.grid(True, alpha=0.3); ax4.legend()
    plt.tight_layout()

    # 全局轨迹
    fig5, ax5 = plt.subplots(1, 1, figsize=(6.8, 6.0))
    ax5.plot(Px, Py, label="P")
    ax5.plot(Mx, My, label="M")
    ax5.plot(Ex, Ey, label="E")
    ax5.set_aspect('equal', 'box'); ax5.set_xlabel("X"); ax5.set_ylabel("Y")
    ax5.grid(True, alpha=0.3); ax5.legend()

    ax5.add_patch(patches.Circle((Px[0],  Py[0]),  r_P, color='red',   fill=False, linestyle='-', alpha=0.8))
    ax5.add_patch(patches.Circle((Mx[0],  My[0]),  r_U, color='green', fill=False, linestyle=':',  alpha=0.8))

    ax5.add_patch(patches.Circle((Px[-1], Py[-1]), r_P, color='red',   fill=False, linestyle='-', alpha=0.8))
    ax5.add_patch(patches.Circle((Mx[-1], My[-1]), r_U, color='green', fill=False, linestyle=':',  alpha=0.8))

    ax5.plot([Px[-1]], [Py[-1]], 'r*', markersize=10)
    ax5.plot([Mx[-1]], [My[-1]], 'g*', markersize=10)
    ax5.plot([Ex[-1]], [Ey[-1]], 'b*', markersize=10)

    ax5.plot([Px[0]], [Py[0]], 'ro', markersize=6)   # P start
    ax5.plot([Mx[0]], [My[0]], 'go', markersize=6)   # M start
    ax5.plot([Ex[0]], [Ey[0]], 'bo', markersize=6)   # E start
    plt.tight_layout()

    # 相对轨迹
    fig6, ax6 = plt.subplots(1, 1, figsize=(6.8, 6.0))
    ax6.plot([0],[0],'k.', markersize=4, label="P (relative)")
    ax6.plot(rho_nodes, np.zeros_like(rho_nodes), 'C1.', markersize=3, label="M (relative)")
    ax6.plot(xe_nodes, ye_nodes, 'C2-', linewidth=1.2, label="E (relative)")
    circle_P  = plt.Circle((0,0), r_P,  fill=False, linestyle='--', alpha=0.5, label="r_P")
    circle_M0 = plt.Circle((rho_nodes[0],0), r_U, fill=False, linestyle=':',  alpha=0.5, label="r_U @ t0")
    ax6.add_patch(circle_P); ax6.add_patch(circle_M0)
    ax6.set_aspect('equal', 'box'); ax6.set_xlabel("x_rel"); ax6.set_ylabel("y_rel")
    ax6.grid(True, alpha=0.3); ax6.legend(loc="best")
    plt.tight_layout()


if __name__ == "__main__":
    # 多级网格序列
    N_list = [100,150,200,250,300,350,400,450,500,550,600]

    sol_prev = None
    guess_prev = None
    T_prev = 30.0

    for idx, N in enumerate(N_list):
        if idx == 0:
            
            sol_prev = build_and_solve(N, init_guess=None, T_init=T_prev, print_level=4)
        else:
            
            guess_curr, T_curr = interpolate_guess(sol_prev, N)
            sol_prev = build_and_solve(N, init_guess=guess_curr, T_init=T_curr, print_level=4)

        
        lambda_node = extract_costate_mid_nodes(sol_prev)
        lam0 = lambda_node[:,0]
        print(f"N={N:4d}: 协态初值 t=0 -> λρ={lam0[0]:+.6f}, λx={lam0[1]:+.6f}, λy={lam0[2]:+.6f}")

    
    lambda_node_final = extract_costate_mid_nodes(sol_prev)
    plot_all(sol_prev, lambda_node_final, title_prefix=f"N={N_list[-1]}")
    plt.show()