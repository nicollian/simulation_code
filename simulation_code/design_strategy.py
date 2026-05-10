import numpy as np
import matplotlib.pyplot as plt

vP = 1.0       # P 的速度
vE = 0.5      # E 的速度
vD = 1.2       # D 的速度
rp = 5.0       # P 的感知半径
rD = 3.0       # D 的屏蔽半径

dt = 0.001      # 时间步长
T_end = 60.0   # 最大仿真时间
t = np.arange(0, T_end + dt, dt) 
N = len(t)

# 初始位置 
xP0 = np.array([0.0, 0.0])
xE0 = np.array([24.0, 1.0])
xD0 = np.array([23.0, 0.0])


xP = np.zeros((2, N))
xE = np.zeros((2, N))
xD = np.zeros((2, N))

# 设置初始值
xP[:, 0] = xP0
xE[:, 0] = xE0
xD[:, 0] = xD0

# 距离数组 (初始化为 nan)
d_PE = np.full(N, np.nan)
d_DE = np.full(N, np.nan)
d_PD = np.full(N, np.nan)
d_DT = np.full(N, np.nan) 

# 初始距离
d_PE[0] = np.linalg.norm(xP0 - xE0)
d_DE[0] = np.linalg.norm(xD0 - xE0)
d_PD[0] = np.linalg.norm(xP0 - xD0)

# ==========================================
# 3. 仿真前预检
# ==========================================
vec_PE0 = xE0 - xP0
dPE0 = np.linalg.norm(vec_PE0)
if dPE0 > rD:
    ePE0 = vec_PE0 / dPE0
    ePEp0 = np.array([-ePE0[1], ePE0[0]])
    term_sqrt = np.sqrt(1 - (rD/dPE0)**2)
    xT0 = xE0 + rD * (-(rD/dPE0)*ePE0 + term_sqrt * ePEp0)
    dDT0 = np.linalg.norm(xD0 - xT0)
    d_DT[0] = dDT0
    
    # kappa 计算
    den_val = np.sqrt(max(rp**2 - rD**2, 0))
    if den_val > 0:
        term_v = np.sqrt(max(vD**2 - vE**2, 0))
        kappa = vE - term_v + (vP*rD)/rp + (vE * rD**2)/(rp * den_val)
        print(f"kappa = {kappa:.6f}")

# ==========================================
# 4. 主循环 (Explicit Euler)
# ==========================================
first_tangent_idx = -1
tol_tangent = 1e-3
K = N 

for k in range(N - 1):
    xPi = xP[:, k]
    xEi = xE[:, k]
    xDi = xD[:, k]
    
    # --- P 控制 ---
    vec_PD = xDi - xPi
    dist_PD = np.linalg.norm(vec_PD)
    uP = vec_PD / dist_PD if dist_PD > 1e-9 else np.zeros(2)
        
    # --- E 控制 ---
    vec_PE = xEi - xPi
    dist_PE = np.linalg.norm(vec_PE)
    if dist_PE > 1e-9:
        uE = vec_PE / dist_PE
        ePE = uE
    else:
        uE = np.zeros(2)
        ePE = np.array([1.0, 0.0])
        
    # --- 切点计算 ---
    ePE_perp = np.array([-ePE[1], ePE[0]])
    rad_arg = 1 - (rD/dist_PE)**2
    if rad_arg < 0: rad_arg = 0
    xT = xEi + rD * (-(rD/dist_PE)*ePE + np.sqrt(rad_arg)*ePE_perp)
    
    current_dDT = np.linalg.norm(xDi - xT)
    d_DT[k] = current_dDT
    
    # --- D 控制 ---
    if current_dDT > tol_tangent:
        deltaTM = (xT - xDi) / current_dDT
        dot_val = np.clip(np.dot(ePE, deltaTM), -1.0, 1.0)
        gamma = np.arccos(dot_val)
        inside_sqrt = vD**2 - (vE * np.sin(gamma))**2
        if inside_sqrt < 0: inside_sqrt = 0
        coeff2 = (-vE * np.cos(gamma) + np.sqrt(inside_sqrt)) / vD
        uD = (vE/vD)*ePE + coeff2 * deltaTM
    else:
        if first_tangent_idx == -1: first_tangent_idx = k
        deltaPM = vec_PD / dist_PD if dist_PD > 1e-9 else np.zeros(2)
        deltaEP = -vec_PE
        deltaEP_perp = np.array([-deltaEP[1], deltaEP[0]])
        c1 = (vE/vD)*(1+(rD/dist_PE)**2)
        c2 = (rD*rD*rD*vE)/(vD*dist_PE**2*np.sqrt(dist_PE**2-rD**2))
        uD = c1*ePE + c2 * deltaEP_perp
        
 
    xP[:, k+1] = xPi + dt * vP * uP
    xE[:, k+1] = xEi + dt * vE * uE
    xD[:, k+1] = xDi + dt * vD * uD
    
    d_PE[k+1] = np.linalg.norm(xP[:, k+1] - xE[:, k+1])
    d_DE[k+1] = np.linalg.norm(xD[:, k+1] - xE[:, k+1])
    d_PD[k+1] = np.linalg.norm(xP[:, k+1] - xD[:, k+1])
    
    if d_PE[k+1] <= rp and d_PE[k] > rp:
        print(f"E被提前捕获，时间 t={t[k+1]:.2f} 秒")
        K = k + 1
        break

# 截断数据
if K < N:
    xP, xE, xD = xP[:, :K], xE[:, :K], xD[:, :K]
    d_PE, d_DE, d_PD, d_DT = d_PE[:K], d_DE[:K], d_PD[:K], d_DT[:K]
    t_plot = t[:K]
else:
    t_plot = t
    xPi, xEi, xDi = xP[:, -1], xE[:, -1], xD[:, -1]
    dist_PE = np.linalg.norm(xPi - xEi)
    if dist_PE > 1e-9:
        ePE = (xEi - xPi) / dist_PE
        ePE_perp = np.array([-ePE[1], ePE[0]])
        rad_arg = 1 - (rD/dist_PE)**2
        if rad_arg < 0: rad_arg = 0
        xT = xEi + rD * (-(rD/dist_PE)*ePE + np.sqrt(rad_arg)*ePE_perp)
        d_DT[-1] = np.linalg.norm(xDi - xT)



axes_rect = [0.1, 0.06, 0.85, 0.85]

fig_size_fixed = (5, 5) 

# --- 图 1：轨迹与圆 ---
fig1 = plt.figure(figsize=fig_size_fixed)
ax1 = fig1.add_axes(axes_rect) 

ax1.plot(xP[0, :], xP[1, :], 'r-', linewidth=2.5) 
ax1.plot(xD[0, :], xD[1, :], '-', color=[0, 0.5, 0], linewidth=2.5) 
ax1.plot(xE[0, :], xE[1, :], 'b-', linewidth=2.5) 

# 初始点
ax1.plot(xP0[0], xP0[1], 'ro', markerfacecolor='r', markersize=5, label=r'$P$')
ax1.plot(xD0[0], xD0[1], 'o', color=[0, 0.5, 0], markerfacecolor=[0, 0.5, 0], markersize=5, label=r'$D$')
ax1.plot(xE0[0], xE0[1], 'bo', markerfacecolor='b', markersize=5, label=r'$E$')

# 终止点
ax1.plot(xP[0, -1], xP[1, -1], 'r*', markersize=10)
ax1.plot(xD[0, -1], xD[1, -1], '*', color=[0, 0.5, 0], markersize=10)
ax1.plot(xE[0, -1], xE[1, -1], 'b*', markersize=10)

# 画圆辅助函数
def plot_circle_xy(ax, center, radius, style, color):
    theta = np.linspace(0, 2*np.pi, 200)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    ax.plot(x, y, style, color=color)

plot_circle_xy(ax1, xP0, rp, '-', 'r')
plot_circle_xy(ax1, xD0, rD, '--', [0, 0.5, 0])
plot_circle_xy(ax1, xP[:, -1], rp, '-', 'r')
plot_circle_xy(ax1, xD[:, -1], rD, '--', [0, 0.5, 0])

# 计算数据范围并设置为正方形区域
all_x = np.concatenate([xP[0, :], xE[0, :], xD[0, :]])
all_y = np.concatenate([xP[1, :], xE[1, :], xD[1, :]])

# 考虑圆的半径
x_min = np.min(all_x) - rp - 1
x_max = np.max(all_x) + rD + 1
y_min = np.min(all_y) - rD - 1
y_max = np.max(all_y) + rD + 1

# 计算x和y的范围
x_range = x_max - x_min
y_range = y_max - y_min

# 取较大的范围，使得显示区域是正方形
max_range = max(x_range, y_range)

# 计算中心点
x_center = (x_min + x_max) / 2
y_center = (y_min + y_max) / 2

# 设置相同的范围，确保是正方形
ax1.set_xlim(x_center - max_range/2, x_center + max_range/2)
ax1.set_ylim(y_center - max_range/2, y_center + max_range/2)

# 设置 Grid 和 Legend
ax1.grid(False)
ax1.tick_params(axis='both', direction='in', labelsize=18)
ax1.legend(loc='best', fontsize=20)


plt.savefig('design_tra_1.png', dpi=300) 


# --- 图 2：距离随时间 ---
fig2 = plt.figure(figsize=fig_size_fixed)
ax2 = fig2.add_axes(axes_rect) 

ax2.plot(t_plot, d_PE, '-', linewidth=3.0, label='$d_{PE}$')
ax2.plot(t_plot, d_DE, '-', linewidth=3.0, label='$d_{DE}$')

ax2.axhline(y=rp, color='gray', linestyle='--', linewidth=2.0)
ax2.axhline(y=rD, color='gray', linestyle='-.', linewidth=2.0)
    
text_x_pos = t_plot[-1] * 0.01 
ax2.text(text_x_pos, rp, f'$r_P$', 
              color='black', fontsize=23, verticalalignment='bottom', fontweight='bold')
ax2.text(text_x_pos, rD, f'$r_D$', 
             color='black', fontsize=23, verticalalignment='bottom', fontweight='bold')

ax2.set_xlim(left=0, right=t_plot[-1])
ax2.set_ylim(bottom=0)
ax2.tick_params(axis='both', direction='in', labelsize=18)


yticks = ax2.yaxis.get_major_ticks()
if len(yticks) > 0:
    yticks[0].label1.set_visible(False)

ax2.legend(loc='best', fontsize=26)


plt.savefig('design_dis_1.png', dpi=300)

plt.show()