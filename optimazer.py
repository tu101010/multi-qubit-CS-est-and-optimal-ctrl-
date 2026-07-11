import cvxpy as cp
import numpy as np
import quantum_basic as qb


def cv_op_solver(observation, measurement_matrix):
    """
    以 observation= measurement_matrix @ x 为约束，最小化 x 的1范数，返回解 x_recovered
    :param observation: 观测值向量
    :param measurement_matrix: 测量矩阵
    :return: 满足约束且1范数最小的向量
    """
    x_hat = cp.Variable(measurement_matrix.shape[1])
    objective = cp.Minimize(cp.norm(x_hat, 1))
    constraints = [(measurement_matrix) @ x_hat == observation]
    problem = cp.Problem(objective, constraints)
    problem.solve()
    x_recovered = x_hat.value
    return x_recovered

def relative_error(x_real,x_est):
    """
    求估计值相对于真实值的相对误差
    :param x_real: 真实值
    :param x_est: 估计值
    :return: 相对误差
    """
    error=cp.norm(x_real-x_est, 1).value / cp.norm(x_real, 1).value
    return error

def refine_cs_result(x,k):
    """
    #对压缩感知的结果进行过滤，筛掉微弱的部分
    :param x: 压缩感知方法得到的估计量
    :param k: 先验的稀疏度（求解量在稀疏表示下不为零的分量个数的上界）
    :return: 过滤掉微弱的部分的估计量
    """
    h=x.copy()
    x_abs=np.abs(x)
    indices=np.argpartition(x_abs, -k)[-k:]
    for i in range(len(x)):
        if i in indices:
            continue
        else:
            h[i]=0
    return h

def recover_H_matrix(h_recover,dim):
    H = np.zeros((2 ** dim, 2 ** dim), dtype=complex)
    for i in range(len(h_recover)):
        if h_recover[i] != 0:
            hamiltonian_base = qb.gen_hami_base_cord(i, dim)
            H_matbase = np.array([[1]])
            for ord in range(dim):
                H_matbase = np.kron(H_matbase, qb.pauli(hamiltonian_base[ord]))
            H = H + (h_recover[i]) * H_matbase
    return H
