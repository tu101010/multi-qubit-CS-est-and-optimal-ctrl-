import numpy as np
from math import factorial
#X=01,Y=10,Z=11,I=00,其分别提供的方程系数为1,0;0,1;1,1;0,0;
# 示例矩阵1，一个6*7矩阵，其每一列对应一个多体项，对应的哈密顿量为H=XXI+XYZ+ZXZ+YYY+YII+IXI+IIZ，
"""
A = np.array([
    [1, 0,1,0,0,0],
    [1,0,0,1,1,1],
    [1,1,1,0,1,1],
    [0,1,0,1,0,1],
    [0,1,0,0,0,0],
    [0,0,1,0,0,0],
    [0,0,0,0,1,1],
]).T%2
"""
#示例矩阵2，对应一个五量子比特系统的哈密顿量，其每一列对应一个多体项
"""
A=np.array([
        [1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1],
        [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1],
        [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1],
        [1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1],
        [0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1]
])
"""



def int_to_binary(num, length):
    """
    将整数转换为指定长度的二进制字符串。

    参数:
    num (int): 要转换的整数。
    length (int): 二进制字符串的长度。

    返回:
    str: 指定长度的二进制字符串。
    """
    # 使用 format() 将数字转换为二进制字符串，并补零到指定长度
    binary_str = format(num, f'0{length}b')
    return binary_str

def get_inf_matrix(n):
    #生成n维Hamiltonian所具有的全部多体项（列向量形式）的矩阵，简称n比特全矩阵
    K = np.zeros((4**n-1,2 * n ), int)

    for i in range(1,4**n):
        binary_str = int_to_binary(i, 2*n)
        #print(binary_str)
        vector = np.array([int(char) for char in binary_str])

        k_vector = vector.reshape(1, -1)
        K[i-1] = k_vector
    return K.T

def get_rand_hamiltonian_matrix(n,m):
    #从n比特全矩阵中随机挑选m列，构成具有m个多体项的Hamiltonian
    Hnum_column=[]
    a=0
    for i in range(m):
        b=np.random.randint(a,4**n-(m-i))
        Hnum_column.append(b)
        a=b+1
    rand_hamiltonian_matrix=get_inf_matrix(n)[:,Hnum_column]
    return rand_hamiltonian_matrix

def rref(A):
    """
    将矩阵 A 转换为简化行阶梯形式 (RREF)，并返回 RREF 和行变换矩阵。

    参数:
        A (np.ndarray): 输入的矩阵。

    返回:
        rref_matrix (np.ndarray): 简化行阶梯形式的矩阵。
        transformation_matrix (np.ndarray): 行变换矩阵。
    """
    m, n = A.shape
    # 初始化行变换矩阵为单位矩阵
    transformation_matrix = np.eye(m)

    # 复制输入矩阵以避免修改原始矩阵
    rref_matrix = A.copy().astype(float)

    # 主元所在的行和列
    pivot_row = 0
    pivot_col = 0

    # 存储主元列的索引
    pivot_columns = []

    while pivot_row < m and pivot_col < n:
        # 找到当前列中绝对值最大的元素作为主元
        max_row = np.argmax(np.abs(rref_matrix[pivot_row:, pivot_col])) + pivot_row
        if rref_matrix[max_row, pivot_col]%2 == 0:
            # 如果当前列全为 0，则跳过该列
            pivot_col += 1
        else:
            # 记录主元所在的列
            pivot_columns.append(pivot_col)

            # 交换当前行和主元所在行
            rref_matrix[[pivot_row, max_row]] = rref_matrix[[max_row, pivot_row]]%2
            transformation_matrix[[pivot_row, max_row]] = transformation_matrix[[max_row, pivot_row]]%2

            # 将主元所在行归一化
            pivot_value = rref_matrix[pivot_row, pivot_col]%2
            rref_matrix[pivot_row] = (rref_matrix[pivot_row] / pivot_value)%2
            transformation_matrix[pivot_row] = (transformation_matrix[pivot_row] / pivot_value)%2

            # 将其他行的当前列消为 0
            for i in range(m):
                if i != pivot_row:
                    factor = rref_matrix[i, pivot_col]%2
                    rref_matrix[i] = rref_matrix[i] - factor * rref_matrix[pivot_row]
                    transformation_matrix[i] = transformation_matrix[i] - factor * transformation_matrix[pivot_row]

            # 移动到下一个主元
            pivot_row += 1
            pivot_col += 1

    return rref_matrix%2, transformation_matrix%2, pivot_columns

def generate_Omatrix(n):
#生成预解矩阵O

#参数n：代表量子比特输的两倍，因为一个量子比特要用一个二元组表示
    O=np.zeros((2,n))
    for i in range(n):
        O[1,i]=1
    return O

def generate_scheme (A):
    """
    用来依次生成解耦方案，解耦方案的后半部分代表一个脉冲序列，假设有三个解耦方案F1,F2,F3，其施加方式为：
    I F3 F2 F3 F1 F3 F2 F3 F1
    """
    r=0
    l=0
    Lambda = np.array([
        [1, 0],
        [1, 1]
    ])
    O =generate_Omatrix(A.shape[0])
    A_copy=A
    while r<A.shape[1]:
        l+=1
        column_storage=[]
        rref_matrix, transformation_matrix, pivot_columns = rref(A_copy)
        Xstart = np.dot(Lambda, O) % 2
        Xend = np.dot(Xstart, transformation_matrix) % 2
        Xcs = Xend.T.flatten('F')
        print("解耦方案F",l)
        print(Xcs)
        Xendpre = np.dot(Lambda, Xend) % 2
        Xendrd = np.dot(Xendpre, A_copy) % 2
        for i in range(A_copy.shape[1]):
            if Xendrd[1,i]==0:
                column_storage.append(i)
            else:
                r+=1
        print(r)
        A_copy=A_copy[:,column_storage]

    return 0

def generate_truncating_scheme (A,truncnum):
    """
    用来依次生成截断解耦方案，截断值truncnum代表所需要生成的解耦方案数量 解耦方案的后半部分代表一个脉冲序列，假设有三个解耦方案F1,F2,F3，其施加方式为：
    I F3 F2 F3 F1 F3 F2 F3 F1
    A为待解耦的哈密顿量包含的多体项构成的矩阵，参考文件开头的示例
    """
    output_scheme=np.zeros((truncnum,A.shape[0]))
    r=0
    l=0
    Lambda = np.array([
        [1, 0],
        [1, 1]
    ])
    O =generate_Omatrix(A.shape[0])
    A_copy=A
    while r<A.shape[1]:
        l+=1
        column_storage=[]
        rref_matrix, transformation_matrix, pivot_columns = rref(A_copy)
        Xstart = np.dot(Lambda, O) % 2
        Xend = np.dot(Xstart, transformation_matrix) % 2
        #print(Xend)
        Xcs = Xend.T.flatten('F')
        #print("解耦方案F",l)
        #print(Xcs)
        output_scheme[l-1,:]=Xend[1,:]
        Xendpre = np.dot(Lambda, Xend) % 2
        Xendrd = np.dot(Xendpre, A_copy) % 2
        for i in range(A_copy.shape[1]):
            if Xendrd[1,i]==0:
                column_storage.append(i)
            else:
                r+=1
        #print("已消",r)
        A_copy=A_copy[:,column_storage]
        if l==truncnum or r>=A.shape[1]:
            return output_scheme[0:l,:]







def num_of_body(dim,bodyset):#计算dim个量子比特下指定多体数的多体项总量
    #参数解释：
    # dim：量子比特数
    #bodyset：多体数集合
    num_body=0
    cards=len(bodyset)
    for per in range(cards):
        k_body=bodyset[per]
        num_body=num_body+(3**k_body)*factorial(dim)/(factorial(k_body)*factorial(dim-k_body))
    return int(num_body)


