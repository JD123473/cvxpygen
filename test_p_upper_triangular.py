import cvxpy as cp 
import numpy as np 
from cvxpygen import cpg

def test_p_upper_v1():
    '''
        El problema de optimización es este:
        u.t H u + q * u 

        Pero vamos a tener como parámetro el tiempo de muestreo 
        
        Por lo que se puede reescribir como:

        u.t @ [T.t @ Q @ T * Ts ** 2  + R] @ u + 2 * e.t @ Q @ T * Ts @ u 

        Pero para que sea DPP, se tiene que hacer el cambio de variable z = u * Ts, 
        por lo que el problema se reformuala como:

        z.t @ [T.t @ Q @ T + R / (Ts ** 2)] @ z + 2 * e.t @ Q @ T * Ts, donde 
        e.t = S @ x_0 - x_ref
    '''
# Parámetros
    N = 2;
    constraintValue = N

    L = 2.5e-3
    q = 1
    r = 1e-3
    nx = 2
    nu = 2

# Variables
    z = cp.Variable(nu * N,
                    name = 'control_action') 

    x_0 = cp.Parameter(nx,
                        name = 'initial_state')  

    x_ref = cp.Parameter(nx * N,
                        name = 'reference_state') 

    Ts = cp.Parameter(1, 
                        name = 'sample_time')

    inv_Ts_squared = cp.Parameter(1, 
                        name = 'inv_Ts_squared', 
                                nonneg = True)
# Matrices de estado
    A = np.eye(2, 2)
    B = - (1 / L) * np.eye(2, 2)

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

        Se tienen que serpare en 2 H para que funcione como DPP,
        es decir:

        u.t H1 u ¡ u.t H2 u
    '''


    H1 = T.T @ Q @ T 
    H1 = 2 * H1

    F = Q @ T 
    q = 2 * (S @ x_0 - x_ref).T @ F 

    cost = 0.5 * cp.quad_form(z, H1) + 0.5 * inv_Ts_squared * cp.quad_form(z, 2 * R) + q @ z 


    lb = -constraintValue * np.ones(nu * N) * Ts
    ub = constraintValue * np.ones(nu * N) * Ts

# Restricciones
    constraints = [lb <= z,
                    z <= ub]

# Problema
    problem = cp.Problem(cp.Minimize(cost),
                            constraints)


    cpg.generate_code(problem, code_dir = 'test_p_v1', solver = 'SCS', wrapper = True, prefix = 'v1_')

# --- verify with cvxpy --- 

    x_0.value = np.random.randint(1, high = 10) * np.random.rand(2) 
                    

    x_ref.value =  np.random.randint(1, high = 10) * np.random.rand(nx * N)
                        
    Ts.value = [1e-3]

    inv_Ts_squared.value = [(1 / (1e-3 * 1e-3))]

    from test_p_v1.cpg_solver import cpg_solve 

    problem.register_solve('CPG', cpg_solve)

    problem.solve(method='CPG', eps_abs=1e-9, eps_rel=1e-9, max_iters=20000, verbose = False)

    cpg_sol = z.value

    problem.solve(solver = 'SCS',  eps_abs=1e-9, eps_rel=1e-9, max_iters=20000)

    scs_sol = z.value

    problem.solve(solver = 'OSQP',  eps_abs=1e-9, eps_rel=1e-9, max_iter=20000)

    osqp_sol = z.value

    assert(cpg_sol.all() == scs_sol.all() == osqp_sol.all())

def test_p_v2():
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

    cpg.generate_code(problem, code_dir = 'test_p_v2', solver = 'SCS', wrapper = True, prefix = 'v2_')

# --- verify with cvxpy --- 

    x_0.value = np.random.randint(1, high = 10) * np.random.rand(2) 
                    

    x_ref.value =  np.random.randint(1, high = 10) * np.random.rand(nx * N)
                        
    H.value = 2 * (T.T @ Q @ T + R)

    from test_p_v2.cpg_solver import cpg_solve 

    problem.register_solve('CPG', cpg_solve)

    problem.solve(method='CPG', eps_abs=1e-9, eps_rel=1e-9, max_iters=20000, verbose = False)

    cpg_sol = u.value

    problem.solve(solver = 'SCS',  eps_abs=1e-9, eps_rel=1e-9, max_iters=20000)

    scs_sol = u.value

    problem.solve(solver = 'OSQP',  eps_abs=1e-9, eps_rel=1e-9, max_iter=20000)

    osqp_sol = u.value

    assert(cpg_sol.all() == scs_sol.all() == osqp_sol.all())
