import numpy as np
import bisect as bs
import scipy.linalg as la
from math import factorial

from linar_mothod_decoupling import generate_truncating_scheme

import quantum_basic as qb

from itertools import accumulate

def divide_evenly(n, parts):#负责划分哈密顿量
    base = n // parts
    remainder = n % parts

    result = [base] * parts
    for i in range(remainder):
        result[i] += 1
    return result

def gen_hamiltonian_base(order,dim,s):
    """
    #将十进制顺序表达的多体项转化成Pauli矩阵的线性组合形式
    """

    hamiltonian_base = np.array([[1]], dtype=complex)
    gammavec = np.zeros(dim)
    for cis in range(dim):  # 生成Hamiltonian的正交基哦
        l_local_cis = np.floor((order) % (4 ** (cis + 1)) / (4 ** cis))
        # print(l_local_cis)
        hamiltonian_base = np.kron( qb.pauli(l_local_cis),hamiltonian_base)
        gammavec[dim - cis - 1] = l_local_cis
    if s==0:
        return hamiltonian_base
    if s==1:
        return gammavec
    if s==2:
        return hamiltonian_base,gammavec


def gen_h_lab(dim):
    h_lab=np.zeros(4**dim)
    for i in range(dim):
        h_lab[[int(3*4**(i))]]=np.random.normal(0,1,size=1)
    for i in range(dim-1):
        h_lab[[int(3*4**(i+1)+3*4**(i))]]=np.random.normal(0,1,size=1)
    return h_lab

def gen_xy_yz_xz_coup(dim):
    h_lab = np.zeros(4 ** dim)
    for i in range(dim-1):
        result=np.random.binomial(1,0.5,size=6)
        h_lab[[int(3 * 4 ** (i + 1) + 2 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[0]
        h_lab[[int(3 * 4 ** (i + 1) + 1 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[1]
        h_lab[[int(1 * 4 ** (i + 1) + 3 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[2]
        h_lab[[int(2 * 4 ** (i + 1) + 3 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[3]
        h_lab[[int(1 * 4 ** (i + 1) + 2 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[4]
        h_lab[[int(2 * 4 ** (i + 1) + 1 * 4 ** (i))]] = 0.1*np.random.normal(0,1,size=1)*result[5]
    return h_lab

def gen_decoder_30b_12cp(dim):
    """
    生成降维哈密顿量与原始哈密顿量之间每项的对应关系
    :param dim: 量子比特数
    :return: 一维对照数组
    """
    decoder=[]
    for i in range(dim):
        for j in range(1,4):
            decoder.append(j*4**i)
    for i in range(dim - 1):
        for l in range(i+1,dim):
            for j in range(1,4):
                for k in range(1,4):
                    decoder.append(j*4**(l)+k*4**i)
    decoder.sort()
    return decoder

def measurement_j_ext(dim):
    """
    #生成一组observable的随机参数，而非矩阵本身
    :param dim: 量子比特数
    :return: observable的随机参数
    """
    measurement_j_ext=[]
    spin = np.random.randint(1, 4, size=1)  # 生成随机可观测量参数1
    local = np.random.randint(1, dim + 1, size=1)  # 生成随机可观测量参数2
    measurement_j_ext.append(spin[0])
    measurement_j_ext.append(local[0])#(b,a),\sigma_b^a
    return measurement_j_ext

def pure_state_ext(dim,config):
    """
        #生成随机初始纯态的参数，而非矩阵本身
        :param dim: 量子比特数
        :return: 纯态的每个单比特态的Bloch坐标构成的列表
    """
    cpl_pure_state=[]
    if config== 1:
        for per in range(dim):
            theta = np.random.uniform(low=0, high=(1) * np.pi, size=1)
            phi = np.random.uniform(low=0, high=(2) * np.pi, size=1)
            x_axim = np.sin(theta)*np.cos(phi)
            y_axim = np.sin(theta)*np.sin(phi)
            z_axim = np.cos(theta)
            rho_pert = [x_axim , y_axim , z_axim]
            cpl_pure_state.append(rho_pert)
    if config==2:
        for per in range(dim):
            spin = np.random.randint(1,4,size=1)
            sign = (-1) ** np.random.randint(1, 3, size=1)
            rho_pert = [0,0,0]
            rho_pert[spin[0]] = sign
            cpl_pure_state.append(rho_pert)
    if config == 3:
        for per in range(dim):
            x_axim = np.random.randn(1)[0]
            y_axim = np.random.randn(1)[0]
            z_axim = np.random.randn(1)[0]
            norm=np.sqrt(x_axim**2+y_axim**2+z_axim**2)
            rho_pert=[(x_axim/norm),(y_axim/norm),(z_axim/norm)]
            cpl_pure_state.append(rho_pert)
    return cpl_pure_state

def Etr_lie_M2(spin,config):
    config_set=[[0,1,1,2/3],[0,8/9,8/9,8/9]]
    for s in range(4):
        for c in range(2):
            if spin==s and config==c:
                return config_set[c][s]

def Etr_M2(spin,config):
    config_set=[[1,1/4,1/4,1/2],[1,1/3,1/3,1/3]]
    for s in range(4):
        for c in range(2):
            if spin == s and config==c:
                return config_set[c][s]

def ETr_gamma_M2(dim,rowvec,config):
    #config=1#（0对应bloch球均匀分布，1对应cube，内接立方体，球面均匀分布）
    valve=0
    for i in range(dim):
        if rowvec[i] == 0:
            continue
        else:
            gplus=1
            for j in range(dim):
                gplus=gplus*Etr_M2(rowvec[j],config)
            valve=valve+Etr_lie_M2(rowvec[i],config)*gplus/(dim*Etr_M2(rowvec[i],config))
    return valve

def ba_true_30_bit_random_mesure_matrix(m,dim,decoder,M_list,S_list):
    """

    :param m: 方程个数
    :param dim: 量子比特数
    :param decoder: 降维哈密顿量与原始哈密顿量每项的对应关系
    :param M_list: 一组随机observable
    :param S_list: 一组随机纯态
    :return: 尺度变换后的测量矩阵
    """
    A=np.zeros((m,len(decoder)), dtype=complex)
    GM=np.zeros((len(decoder),len(decoder)))
    for row in range(m):
        if row % (int(m / 10 + 1)) == 0:
            print(f"运行进度 {100 * row / m}%")
        for col in range(len(decoder)):
            phi_ij=1
            hamilton_base=qb.gen_hami_base_cord(decoder[col],dim)
            for cis in range(dim):
                if cis ==M_list[row][1]-1:
                    continue
                if hamilton_base[cis]==0:
                    phi_ij=phi_ij
                else:
                    phi_ij=S_list[row][cis][hamilton_base[cis]-1]*phi_ij
            rho_b_a=(qb.pauli(0) + S_list[row][M_list[row][1]-1][0]* qb.pauli(1) + S_list[row][M_list[row][1]-1][1] * qb.pauli(2) + S_list[row][M_list[row][1]-1][2]* qb.pauli(3))/ 2
            M_b_a=qb.pauli(M_list[row][0])
            sigma_alp=qb.pauli(hamilton_base[M_list[row][1]-1])
            Lie_result=np.trace(sigma_alp@(M_b_a@rho_b_a-rho_b_a@M_b_a))
            phi_ij=phi_ij*Lie_result
            Ealpha = 1 / (np.sqrt(ETr_gamma_M2(dim, hamilton_base,1)))
            if row==0:
                GM[col,col]=(np.sqrt(ETr_gamma_M2(dim, hamilton_base,1)))
            #print("gamma",np.sqrt(ETr_gamma_M2(dim, hamilton_base)))
            if np.sqrt(ETr_gamma_M2(dim, hamilton_base,1))==0:
                print(f'error order{decoder[col]}')
                print(hamilton_base)

            A[row, col] = np.real(phi_ij * Ealpha * (1j))
    return A,GM

def gen_in_bath_obeserve_data(x,t,dim,decoder,mlist,slist,m,lenth,bath_inf,noise_strenth,config):#在开放量子系统中模拟实验测量结果
    """
    参数解释：
    x：hamiltonian的约化向量表示
    t：测量的时间点
    dim：qubit个数
    decoder：hamiltonian的向量表示对照表
    mlist：实验中随机选取的Observable列表，列表中的每个元素为observable的矩阵表示
    slist：实验中随机选取的乘积态列表，列表中的每个元素为态的矩阵表示
    m：实验组数

    lenth、bath_inf：含噪版本的噪声输入相关参数，暂不必了解
    config：配置参数，0对应不时变的Hamiltonian，1对应时变版本

    """
    p_vec = np.zeros(m)
    unitary=np.eye(2**dim)
    dt=t/lenth
    not_zero=[]
    for i in range(len(x)):
        if x[i] != 0:
            not_zero.append(i)
    #print("非零位",not_zero)
    #stat=time.perf_counter()
    for seq in range(lenth):
        h=np.zeros(len(x))
        H = np.zeros((2 ** dim, 2 ** dim), dtype=complex)
        sprase=0
        for j in not_zero:
            h[j]=x[j]+noise_strenth*bath_inf[sprase][seq]*config
            sprase += 1
            #print('sprase',sprase)
        for location in not_zero:
            base_num = decoder[location]
            hamiltonian_base = gen_hamiltonian_base(base_num, dim,0)
            H = H + (h[location]) * hamiltonian_base
        unitary = np.dot(la.expm((1j) * dt * (H+H.T.conj())/2),unitary )
    #print(np.dot(unitary,unitary.T.conj()))
    #endt=time.perf_counter()
    #print("haoshi",endt-stat)
    if config ==0:
        for i in range(m):
            transistant = unitary.T.conj() @ slist[i] @ unitary @ ((mlist[i] + np.eye(2 ** dim) )/2)
            #print(np.trace(transistant))
            bonuli_p = np.real(np.trace(transistant))
            #print("bo",bonuli_p)
            bonuli_result = np.random.binomial(1, bonuli_p, 10**4)
            p_lim=np.mean(bonuli_result)
            height = 2 * p_lim - 1
            p_vec[i] = np.real(height - np.trace(np.dot(slist[i], mlist[i])))
            #p_vec[i]=2*bonuli_p-1-np.real(np.trace(np.dot(slist[i], mlist[i]))) #如须假设无频率估计误差，取消这行的注释
    if config==1:
        for i in range(m):
            transistant = unitary.T.conj() @ slist[i] @ unitary @ ((mlist[i] + np.eye(2 ** dim) )/2)
            #print(np.trace(transistant))
            bonuli_p = np.real(np.trace(transistant))
            #print("bo",bonuli_p)
            bonuli_result = np.random.binomial(1, bonuli_p, 1)
            p_lim=np.mean(bonuli_result)
            height = 2 * p_lim - 1
            #p_vec[i] = np.real(height - np.trace(np.dot(slist[i], mlist[i])))
            p_vec[i]=2*bonuli_p-1-np.real(np.trace(np.dot(slist[i], mlist[i])))  #如须假设无频率估计误差，取消这行的注释

    return p_vec


def gen_30bit_ob_data(x,t,dim,decoder,mlist,slist,m,lenth,th,config,cut):
    """
        参数解释：
        x：hamiltonian的约化向量表示
        t：测量的时间点
        dim：qubit个数
        decoder：hamiltonian的向量表示对照表
        mlist：实验中随机选取的Observable列表，
        slist：实验中随机选取的乘积态列表，
        m：实验组数
        lenth：含噪版本的噪声输入相关参数，暂不必了解
        config：配置参数，0对应不时变的Hamiltonian，1对应时变版本

        """
    p_vec = np.zeros(m)
    unitary = np.eye(2 ** dim)
    dt = t / lenth
    not_zero = []
    for i in range(len(x)):
        if x[i] != 0:
            not_zero.append(i)
    h = np.zeros(len(x))
    H = np.zeros((2 ** dim, 2 ** dim), dtype=complex)
    for j in not_zero:
        h[j] = x[j]
    for location in not_zero:
        base_num = decoder[location]

        hamiltonian_base = qb.gen_hami_base_cord(base_num,dim*cut)

        hamiltonian_base=hamiltonian_base[(th)*10:(1+th)*10]
        H_matbase=np.array([[1]])
        for ord in range(dim):
            H_matbase=np.kron(H_matbase,qb.pauli(hamiltonian_base[ord]))
        H = H + (h[location]) * H_matbase
    for seq in range(lenth):
        unitary = np.dot(la.expm((1j) * dt * (H + H.T.conj()) / 2), unitary)

    if config == 0:
        for i in range(m):
            M_i_vec=np.zeros(3*dim)
            M_i_vec[mlist[i][1]-1]=mlist[i][0]
            M_i_vec_cut=M_i_vec[(th)*10:(1+th)*10]
            M_i_mat=np.array([[1]])
            for l in range(dim):
                M_i_mat=np.kron(M_i_mat,qb.pauli(M_i_vec_cut[l]))
            state_mat=np.array([[1]])
            for l in range(dim):
                rho_l=(qb.pauli(0) + slist[i][l+th*10][0] * qb.pauli(1) + slist[i][l+th*10][1] * qb.pauli(2) +slist[i][l+th*10][2] * qb.pauli(3)) / 2
                state_mat=np.kron(state_mat,rho_l)
            transistant = unitary.T.conj() @ state_mat @ unitary @ ((M_i_mat + np.eye(2 ** dim)) / 2)
            bonuli_p = np.real(np.trace(transistant))
            p_vec[i]=bonuli_p
    return p_vec

def gen_bit_ob_data(x,t,big_dim,small_dim,decoder,mlist,slist,m,lenth,th,config,partition):
    """
        参数解释：
        x：hamiltonian的约化向量表示
        t：测量的时间点
        dim：qubit个数
        decoder：hamiltonian的向量表示对照表
        mlist：实验中随机选取的Observable列表，列表中的每个元素为observable的矩阵表示
        slist：实验中随机选取的乘积态列表，列表中的每个元素为态的矩阵表示
        m：实验组数
        lenth：含噪版本的噪声输入相关参数，暂不必了解
        config：配置参数，0对应不时变的Hamiltonian，1对应时变版本

        """
    p_vec = np.zeros(m)
    unitary = np.eye(2 ** small_dim)
    dt = t / lenth
    not_zero = []
    for i in range(len(x)):
        if x[i] != 0:
            not_zero.append(i)
    h = np.zeros(len(x))
    H = np.zeros((2 ** small_dim, 2 ** small_dim), dtype=complex)
    for j in not_zero:
        h[j] = x[j]
    partisum_of_p = [0]+list(accumulate(partition))
    for location in not_zero:
        base_num = decoder[location]
        hamiltonian_base = qb.gen_hami_base_cord(base_num,big_dim)
        hamiltonian_base=hamiltonian_base[partisum_of_p[th]:partisum_of_p[th+1]]

        H_matbase=np.array([[1]])
        for ord in range(small_dim):
            H_matbase=np.kron(H_matbase,qb.pauli(hamiltonian_base[ord]))
        H = H + (h[location]) * H_matbase
    for seq in range(lenth):
        unitary = np.dot(la.expm((1j) * dt * (H + H.T.conj()) / 2), unitary)

    if config == 0:
        for i in range(m):
            M_i_vec=np.zeros(big_dim)
            M_i_vec[mlist[i][1]-1]=mlist[i][0]
            M_i_vec_cut=M_i_vec[partisum_of_p[th]:partisum_of_p[th+1]]
            M_i_mat=np.array([[1]])
            for l in range(small_dim):
                M_i_mat=np.kron(M_i_mat,qb.pauli(M_i_vec_cut[l]))
            state_mat=np.array([[1]])
            for l in range(small_dim):
                rho_l=(qb.pauli(0) + slist[i][l+partisum_of_p[th]][0] * qb.pauli(1) + slist[i][l+partisum_of_p[th]][1] * qb.pauli(2) +slist[i][l+partisum_of_p[th]][2] * qb.pauli(3)) / 2
                state_mat=np.kron(state_mat,rho_l)
            transistant = unitary.T.conj() @ state_mat @ unitary @ ((M_i_mat + np.eye(2 ** small_dim)) / 2)
            bonuli_p = np.real(np.trace(transistant))
            p_vec[i]=bonuli_p
    return p_vec

def gen_y0(M_list,S_list,m):
    y_0=np.zeros(m)
    for i in range(m):
        y_0[i]=S_list[i][M_list[i][1]-1][M_list[i][0]-1]
    return y_0


def gen_anybit_hamiltonian_ob_data(time_point,dim,decoder,mlist,slist,m,lenth,config,sparsity):
    """
    生成仿真的随机哈密顿量，以及在对应时间点下的观测数据
    :param time_point: 测量的时间点集合
    :param dim: 量子比特数
    :param decoder: 降维哈密顿量与原始哈密顿量之间的多体项对照表
    :param mlist: 一组随机observable
    :param slist: 一组随机纯态
    :param m: 方程个数
    :param lenth:
    :param config:
    :param sparsity: 稀疏度
    :return: 观测数据向量
    """
    vec_len=len(decoder)
    #print("vec_len",vec_len)
    h_vec = np.zeros(vec_len)
    p_result=np.ones((len(time_point),m))
    part = (dim - 1) // 10 + 1
    #print("part", part)
    partition = divide_evenly(dim, part)
    #print("partition", partition)
    if dim <= 10:
        h_vec[np.random.choice(vec_len, sparsity, replace=False)] = np.random.randn(sparsity)
        for time_seq in range(len(time_point)):
           p_result[time_seq,:] = gen_bit_ob_data(h_vec,time_point[time_seq],dim,dim,decoder,mlist,slist,m,lenth,0,config,partition)
    else:
        partisum_of_p=list(accumulate(partition))
        sparsity_part=divide_evenly(sparsity,part)
        for cut in range(part):
            max_base_num=3*4**(partition[cut]-1)+3*4**(partition[cut]-2)
            vec_len_cut=bs.bisect_left(decoder,max_base_num)+1
            #print("vec_len_cut",vec_len_cut)
            #print(bs.bisect_left(decoder,max_base_num))
            H_vec_cut=np.zeros(vec_len_cut)
            H_vec_cut[np.random.choice(vec_len_cut, sparsity_part[cut], replace=False)] = np.random.randn(sparsity_part[cut])
            ind1 = np.nonzero(H_vec_cut)[0].tolist()#稀疏项在切割解子空间索引
            ind = [(4 ** (partisum_of_p[part-1]-partisum_of_p[cut])) * decoder[l] for l in ind1]#稀疏项集合
            ind2 = [i for i, val in enumerate(decoder) if val in ind]#稀疏项在解空间索引
            h_vec[ind2]=H_vec_cut[ind1]
            p_result_cut=np.zeros((len(time_point),m))
            for time_seq in range(len(time_point)):
                p_result_cut[time_seq, :] = gen_bit_ob_data(H_vec_cut[ind1], time_point[time_seq], dim,partition[cut] ,ind, mlist, slist, m,lenth, cut, config,partition)
            p_result=p_result_cut*p_result
    return h_vec,p_result

def trans_sapce_subspace(decoder,dim,x):

    """
    #将压缩后的哈密顿量向量转换成原始哈密顿量
    :param decoder: 降维哈密顿量与原始哈密顿量之间的多体项对照表
    :param dim: 量子比特数
    :param x: 降维哈密顿量向量
    :return: 原始哈密顿量向量
    """
    h=np.zeros(4**dim)
    for i in range(len(x)):
        h[decoder[i]]=x[i]
    return h

def trans_hvec_to_matrix(hvec,dim):
    """
    #把原始向量形式的哈密顿量转化为哈密顿矩阵（以便DD）
    """

    indices = np.nonzero(hvec)[0]
    order_indices = np.argsort(hvec[indices])[::-1]
    lenth=len(indices)
    hmarix=np.zeros((2*dim,lenth),dtype=int)
    col=0
    for i in indices:
        gammavec = gen_hamiltonian_base(i,dim,1)
        hmarix[:,col]=qb.trans_4dig_2dig(gammavec,0)[:,0]
        col+=1
    hmarix=hmarix[:,order_indices]
    return hmarix



def DD_pause_order(scheme_num):
    """
    根据解耦方案给出脉冲的时间序列,比如解耦方案为F1，F2，输出序列为F2F1F2F1，若为三比特系统，F1的具体形式为脉冲，比如XXY
    """

    int(scheme_num)
    order_0=np.array([1,1], dtype=int)
    if scheme_num ==1:
        return order_0
    elif scheme_num >=2:
        for cut in range(2,scheme_num+1):
            order_n_1=order_0
            order_n=cut*np.ones(2**cut, dtype=int)
            order_n[1:2**cut:2]=order_n_1
            order_0=order_n
            #print(order_0)
        return order_0

def gen_scheme_test(dim):
    """
    生成对照组的解耦方案，即对每个比特随即进行XY4，YZ4，XZ4等序列解耦，三比特的例子为，F1=XXY，F2=ZYZ
    """
    scheme_test=np.zeros((2,dim),dtype=int)
    spin_set=[1,2,3]
    for i in range(dim):
        samples=np.random.choice(spin_set, size=2, replace=False).tolist()
        scheme_test[0,i]=samples[0]
        scheme_test[1,i]=samples[1]
    return scheme_test

def cal_Uni_in_ctrled_system(H, scheme,dim,t):
    """
    生成在系统哈密顿量H下演化时长t对应的酉矩阵
    :param H: 哈密顿量矩阵形式
    :param scheme: 解耦策略
    :param dim: 量子比特个数
    :param t: 演化时间
    :return: 酉演化矩阵
    """
    scheme_num = scheme.shape[0]
    unitary = np.eye(2 ** dim)
    dt = t / (2 ** scheme_num)
    H_dt_unitary = la.expm((1j) * dt * (H + H.T.conj()) / 2)
    dd_order = DD_pause_order(scheme_num)
    # print("顺序",dd_order)
    for seq in range(len(dd_order)):
        Pauli_pause = np.array([[1]])
        scheme_th = dd_order[seq]
        for i in range(dim):
            Pauli_pause = np.kron(Pauli_pause, qb.pauli(scheme[scheme_th - 1, i]))
        unitary = np.dot(unitary, np.dot(H_dt_unitary, Pauli_pause))
    return unitary

def gen_DD_scheme(h_recover,dim):
    """
    生成解耦策略
    :param h_recover: 原始哈密顿量向量
    :param dim: 量子比特数
    :return: 解耦策略
    """
    H_matrix = trans_hvec_to_matrix(h_recover, dim)
    scheme_2_dig = generate_truncating_scheme(H_matrix, 2)
    scheme_4_dig = qb.trans_2dig_4dig(scheme_2_dig)
    return scheme_4_dig

