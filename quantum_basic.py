import numpy as np
import scipy.linalg as la
from math import factorial

def metric_func(state_A,state_B):
    """
    衡量两个态之间的距离，即Frobenius范数诱导的距离
    """
    distance=np.real(np.trace(np.dot(state_A-state_B,(state_A-state_B).T.conj())))
    distance=np.sqrt(distance)
    return distance

def kronecker_delta(i, j):
    """
    kronecker_delta函数
    """
    return 1 if i == j else 0

def pauli(n):
    """
    定义Pauli矩阵，0，1，2，3对应I，X，Y，Z
    """
    PauliI=np.array([[1,0],[0,1]],dtype=complex)
    PauliX=np.array([[0,1],[1,0]],dtype=complex)
    PauliY=np.array([[0,-1j],[1j,0]],dtype=complex)
    PauliZ=np.array([[1,0],[0,-1]],dtype=complex)
    if n==0:
        return PauliI
    if n==1:
        return PauliX
    if n==2:
        return PauliY
    if n==3:
        return PauliZ

def checkout_hamiltonain(num,dim):
    """
    #检测十进制表达的多体项对应的多体数,比如对于3比特系统，1->001->IIX->1体，5->011->IXX->2体，13->111->XXX->3体
    :param num:  Pauli基的十进制下标
    :param dim: 系统的qubit数
    :return: 多体项对应的多体数
    """
    sparasy=0
    for cis in range(dim):
        l_local_cis = np.floor(num % (4 ** (cis + 1)) / (4 ** cis))
        if l_local_cis != 0:
            sparasy += 1
    return sparasy

def gen_hami_base_cord(order,dim):
    """
    根据Pauli基的下标计算其张量表示(默认0，1，2，3对应I，X，Y，Z)，比如对于3比特系统，1->001->(0,0,1)，2->002->(0,0,2)，4->010->(0,1,0)
    :param order: Pauli基的十进制下标
    :param dim: 系统qubit数量
    :return: Pauli 基的张量表示
    """
    gammavec = np.zeros(dim,int)
    for cis in range(dim):  # 生成Hamiltonian的正交基哦
        l_local_cis = np.floor((order) % (4 ** (cis + 1)) / (4 ** cis))
        # print(l_local_cis)
        gammavec[dim - cis - 1] = l_local_cis
    return gammavec

def trans_4dig_2dig(base,mod):
    """
    #把四进制表示的多体项表示成二进制表示的多体项。如[1,2,3]-->[1,0,0,1,1,1]
    :param base: 四进制坐标表示的多体项
    :param mod：模式参数，
        mod==0：矩阵系数模式，[1,2,3]-->[1,0,0,1,1,1]
        mod==1：解耦方案模式，[1,2,3]-->[0,1,1,0,1,1]
    :return: 二进制表示的多体项
    """
    dim=len(base)
    newbase=np.zeros((2*dim,1),dtype=int)
    if mod == 0:
        for i in range(dim):
            newbase[2*i,0] = np.floor(base[i]%2/1)
            newbase[2*i+1,0] = np.floor(base[i]%4/2)
    if mod == 1:
        for i in range(dim):
            newbase[2*i,0] = np.floor(base[i]%4/2)
            newbase[2*i+1,0] = np.floor(base[i]%2/1)
    return newbase

def trans_2dig_4dig(scheme):
    """
    #把二进制表示的解耦方案表示成四进制表示的解耦方案，例子np.array([[1,0,0,1,1,1],[1,1,0,1,1,1],[1,0,1,1,1,1]])-->np.array([[2,1,3].[3,1,3],[2,3,3]])
    :param scheme: 二进制解耦方案
    :return: 四进制解耦方案
    """

    dim=int(scheme.shape[1]/2)
    schemes_num=scheme.shape[0]
    pauli_scheme=np.zeros((schemes_num,dim),dtype=int)
    for i in range(schemes_num):
        for col in range(dim):
            pauli_scheme[i,col]=2*scheme[i,2*col]+scheme[i,2*col+1]
    return pauli_scheme

def DD_H_rest(scheme,loc,dim):
    """
    #生成被DD解耦后的哈密顿量，检测对应多体项（Pauli基）是否被解耦，返回一个指示值，1为被解耦，0为未被解耦
    :param scheme: DD脉冲序列
    :param loc: Pauli基对应的十进制下标
    :param dim: 系统qubit数
    :return: 指示值，1为被解耦，0为未被解耦
    """
    f_ortho=0
    gammavec = np.zeros(dim)
    for cis in range(dim):
        l_local_cis = np.floor((loc + 1) % (4 ** (cis + 1)) / (4 ** cis))
        gammavec[dim - cis - 1] = l_local_cis
    #print(gammavec)
    two_dig_gammavec=trans_4dig_2dig(gammavec,0)
    for row in range(scheme.shape[0]):
        schemerow=scheme[row]
        two_dig_scheme=trans_4dig_2dig(schemerow,1)
        ortho= (two_dig_gammavec.T @ two_dig_scheme)[0,0]
        ortho=ortho%2
        if ortho > f_ortho:
            f_ortho=ortho
    return f_ortho


def int_array_to_letters(arr):
    # 定义映射：整数 -> 字母
    mapping = {0: 'I', 1: 'X', 2: 'Y', 3: 'Z'}

    # 转换
    return ''.join(mapping[x] for x in arr)