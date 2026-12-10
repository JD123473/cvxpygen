import cvxpy as cp 
from cvxpy.reductions.solvers import solver
import numpy as np 
from cvxpygen import cpg

'''
    El problema de optimización es este:
    u.t H u + q * u 
    
'''
# Parámetros
N = 2
constraintValue = N

Ts = 1e-3
L = 2.5e-3
q = 1
r = 1e-3
nx = 2
nu = 2

# Variables
u = cp.Variable(nu * N,
                name = 'control_action') 

x_0 = cp.Parameter(nx,
                    name = 'initial_state')  

x_ref = cp.Parameter(nx * N,
                    name = 'reference_state') 

H = cp.Parameter((nu * N, nu * N), 
                    name = 'H_matrix', 
                    PSD = True)   # toda la matriz H es parámetro

# Matrices de estado
A = np.eye(2, 2)
B = - (Ts / L) * np.eye(2, 2)

# --- pesos --- 
Q = q * np.eye(nx * N, nx * N)
R = r * np.eye(nu * N, nu * N)

# --- formulación condensada --- 
'''
En este caso, se tiene Sx(t) + Tu(t)

Particularmente, S es un vector vertical compuesto de A^(j + 1)

Donde j corresponde a la row del vector 

Para T, se tiene una diagonal de A^(j - i) * B, donde j corresponde

a la row e i a la columna


S tiene las dimensiones horizontales nx y las verticales N * nx

T tiene las dimensiones verticales nx * N y horizontales nu * N

'''

S = np.zeros([nx * N, nx])
T = np.zeros([nx * N, nu * N])

horizontal_mat = []

for row in range(N):
    S[row * nx : (row + 1) * nx, :] = np.linalg.matrix_power(A, row + 1)

    vertical_mat = []

    for column in range(N): 

        '''
        Se generan todas las columnas poniendo los bloques con vstack 
        y luego las filas con hstack
        '''
        
        if column < row:
            mat = np.zeros((nx, nu))
        else:
            mat = np.linalg.matrix_power(A, column - row) @ B 

        vertical_mat.append(mat)

    mat = np.vstack(vertical_mat)
    
    horizontal_mat.append(mat)

T = np.hstack(horizontal_mat)


'''
    u.t H u + q * u + C

    q = 2 * [S * x - ref] .t * F 
    H = T.t * Q * T + R 
    F = Q * T

    H =T.T @ Q @ T + R 
    H = 2 * H

    En esta versión H no se separa: se pasa completa como parámetro.
    Afuera se calcula como:

    H = 2 * (T.T @ Q @ T + R / Ts ** 2)
'''

F = Q @ T 
q = 2 * (S @ x_0 - x_ref).T @ F 


cost = 0.5 * cp.quad_form(u, H) + q @ u 

lb = -constraintValue * np.ones(nu * N) 
ub = constraintValue * np.ones(nu * N) 

# Restricciones
constraints = [lb <= u,
                u <= ub]

# Problem
problem = cp.Problem(cp.Minimize(cost),
                        constraints)

cpg.generate_code(problem, code_dir = 'test_p_v2', solver = 'SCS', wrapper = True)

# --- verify with cvxpy --- 

x_0.value = np.random.randint(1, high = 10) * np.random.rand(2) 
                   

x_ref.value =  np.random.randint(1, high = 10) * np.random.rand(nx * N)
                      
H.value = 2 * (T.T @ Q @ T + R)

from test_p_v2.cpg_solver import cpg_solve 

problem.register_solve('CPG', cpg_solve)

problem.solve(method='CPG', eps_abs=1e-9, eps_rel=1e-9, max_iters=20000)

print(u.value)


problem.solve(solver = 'SCS',  eps_abs=1e-9, eps_rel=1e-9, max_iters=20000)

print(u.value)

problem.solve(solver = 'OSQP',  eps_abs=1e-9, eps_rel=1e-9, max_iter=20000)

print(u.value)


