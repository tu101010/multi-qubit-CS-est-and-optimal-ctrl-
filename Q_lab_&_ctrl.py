import numpy as np
from simulation_lab import*
from quantum_basic import *
from optimazer import *
import time



#------运行输入------#
simu_times=5 #仿真次数, 若包含控制，建议不宜设置超过5，可能运行比较慢

dim=10 #qubit数

m=20 #方程个数

k=17 #稀疏度设置

t=5*10**(-2) #测量的时间点

evolve_t=t #演化时长，方便起见，与测量时间点一致，如需修改，最好相对t线性修改

log_measure_shot=6 #log(单个可观测量测量次数)

test_state_num=100 # 最优控制流程中的测试态数量


#-----代码控制参数-----#
print("1:仅估计")
print("2:仅控制")
print("3:估计+控制")

while True:
    try:
        code_ctrl_config= int(input("请选择代码执行流程: "))
        if code_ctrl_config in [1,2,3]:
            if code_ctrl_config==1:
                break
            else:
                if dim <=10 :
                    break
                else:
                    print("输入无效，若流程中含有控制，设置比特数“dim”不超过10，请重新输入")
    except ValueError:
        print("输入无效，请重新输入")


#------代码主体------#

data_dict={} #储存仿真结果的字典

if code_ctrl_config in [1,3]:
    decod=gen_decoder_30b_12cp(dim)
    n=len(decod)
    lenth=1
    M_list=[measurement_j_ext(dim) for i in range(m)]
    S_list=[pure_state_ext(dim,3) for j in range(m)]
    y_0=gen_y0(M_list,S_list,m)


    A_tm,GM=ba_true_30_bit_random_mesure_matrix(m,dim,decod,M_list,S_list)
    print("测量矩阵生成完毕")
    GM_inv=np.linalg.inv(GM)
    print("变换矩阵生成完毕")
    data_dict[f'Measurement mstrix']=A_tm
    data_dict[f'transformation matrix']=GM
    data_dict[f'Measurement list']=M_list
    data_dict[f'State list']=S_list

    kapp = 0.4  # 二阶修正法比例系数,0.4经验证已接近最优比例
    tymat = np.array([[t, t ** 2], [kapp * t, (kapp * t) ** 2]]) #二阶修正法子问题系数矩阵
    solve_tymat = np.linalg.inv(tymat)

    estimate_result=[] #记录估计结果
    guolvwucha=[] #记录估计的相对误差
    guolvwucha_sec=[] #记录估计的相对误差-带二阶修正


if code_ctrl_config in [2,3]:
    scheme_record=[]
    meanerr1=[] #记录实验组平均态保持误差
    meanerr2=[] #记录对照组平均态保持误差
    keeprate=[]

start_t = time.perf_counter()


for times in range(simu_times):
    if times==1:
        end_t = time.perf_counter()
        print(f"单次执行时间: {end_t - start_t:.4f} 秒")
    if times % (int(simu_times / 100+1)) == 0:
        print(f"运行进度 {100 * times / simu_times}%")

    if code_ctrl_config in [1,3]:
        ##----------哈密顿量估计流程----------##

        Obset = np.zeros((2, m))
        ###-----生成随机哈密顿量并获取测量值-----###
        x,p_mat=gen_anybit_hamiltonian_ob_data([t,t*kapp],dim,decod,M_list,S_list,m,lenth,0,k)

        ####---以下步骤为模拟真实测量-----####
        p_mat_real=np.zeros((3,m))
        for i in range(m):
            bonuli_test = np.random.binomial(1, p_mat[0,i], 5 * 10 ** (log_measure_shot - 1))
            bonuli_test_1 = np.random.binomial(1, p_mat[1,i], 5 * 10 ** (log_measure_shot - 1))
            bonuli_test_cp = np.random.binomial(1, p_mat[1,i], 5 * 10 ** (log_measure_shot - 1))
            p_mat_real[0,i] = np.mean(bonuli_test)
            p_mat_real[1,i] = np.mean(bonuli_test_1)
            p_mat_real[2,i] = np.mean(bonuli_test_cp)
        y=2*p_mat_real[0,:]-np.ones(m)-y_0
        y_1=2*p_mat_real[1,:]-np.ones(m)-y_0
        y_1od=p_mat_real[1,:]+p_mat_real[2,:]-np.ones(m)-y_0


        ###-----二阶修正法-----###
        Obset[0, :] = y
        Obset[1, :] = y_1
        second_K = solve_tymat @ Obset
        second_K = second_K[1]
        #print(second_K)
        y_sec = y - second_K * t ** 2

        y_con = kapp*t * A_tm @ GM @ x
        y_con_sec = t * A_tm @ GM @ x

        wucha1=cp.norm((y_con - y_1od), 1).value / cp.norm(y_con, 1).value
        wucha2=cp.norm((y_con_sec-y_sec), 1).value / cp.norm(y_con_sec, 1).value
        #print("wucha1", wucha1)
        #print("wucha2", wucha2)



        ###-----恢复的信号-不带二阶修正-----###
        x_recovered = GM_inv @ cv_op_solver(y_1od,(kapp*t * A_tm))
        x_recovered_c = refine_cs_result(x_recovered, k)
        guolv = relative_error(x, x_recovered_c)
        guolvwucha.append(guolv)


        ###-----恢复的信号-带二阶修正-----###
        x_recovered_1 = GM_inv @ cv_op_solver(y_sec, (t * A_tm))
        x_recovered_c_1 = refine_cs_result(x_recovered_1, k)
        guolve_sec = relative_error(x, x_recovered_c_1)
        guolvwucha_sec.append(guolve_sec)


        ###-----输出估计的哈密顿量-----###
        result_h=[]
        for i in range(len(decod)):
            if x_recovered_c_1[i]==0:
                continue
            bodys_array=qb.gen_hami_base_cord(decod[i],dim)
            body_item=[x_recovered_c_1[i],qb.int_array_to_letters(bodys_array)]
            result_h.append(body_item)
        estimate_result.append(result_h)

        print("哈密顿量估计结果",result_h) #列表中每一项为估计哈密顿量的多体项及其强度，如[0.9,[1,2,0]]代表 0.9XYI

        if code_ctrl_config in [3]:
            ###-----恢复估计向量至原始长度-----###
            h_recover_or=trans_sapce_subspace(decod,dim,x_recovered_c_1)

            ###-----计算估计的哈密顿量矩阵-----###
            H_mat=recover_H_matrix(h_recover_or,dim)


    if code_ctrl_config in [2,3]:
        ##------------最优控制流程------------##

        ###-----生成随机测试态集合-----###
        state_lab = []
        for i in range(test_state_num):
            p_state_ext = pure_state_ext(dim, 3)
            p_state= np.array([[1]], dtype=complex)
            for per in range(dim):
                p_state_cp=(qb.pauli(0)+p_state_ext[per][0]* qb.pauli(1)+p_state_ext[per][1]* qb.pauli(2)+p_state_ext[per][2]*qb.pauli(3))/2
                p_state=np.kron(p_state, p_state_cp)
            state_lab.append(p_state)
        print("测试态生成完毕")

        ###-----输入估计的哈密顿量向量及矩阵形式-----###
        if code_ctrl_config in [2]:
            while True:
                try:
                    if times>0:
                        break
                    print("1:随机生成哈密顿量")
                    print("2:自行输入哈密顿量")
                    choice=int(input("请选择以上选项中的一个: "))
                    if choice in [1,2] :
                        break
                except ValueError:
                    print("请选择1或者2")
            if choice==1:
                codebook=gen_decoder_30b_12cp(dim)
                x_vec_for_h=np.zeros(len(codebook))
                x_vec_for_h[np.random.choice(len(codebook), k, replace=False)] = np.random.randn(k)
                h_vec_input=trans_sapce_subspace(codebook,dim,x_vec_for_h)
                H_matrix_input=recover_H_matrix(h_vec_input,dim)
            if choice==2:
                h_vec_input=np.array(list(map(float, input("请输入长度为4^dim的数组（空格分隔）: ").split())))
                H_matrix_input=recover_H_matrix(h_vec_input,dim)

        else:
            ####此仿真示例直接输入前步骤的得到的结果
            h_vec_input=h_recover_or
            H_matrix_input=H_mat

        ###-----生成动态解耦方案以及对照组方案（随机XY4）-----###
        scheme=gen_DD_scheme(h_vec_input,dim)
        scheme_con=gen_scheme_test(dim)

        dd_order_scheme=DD_pause_order(scheme.shape[0])
        scheme_result_output=[]
        for location in range(len(dd_order_scheme)):
            pause_timepoint=scheme[dd_order_scheme[location]-1,:]
            pause_timepoint_symbol=qb.int_array_to_letters(pause_timepoint)
            scheme_result_output.append(pause_timepoint_symbol)

        scheme_record.append(scheme_result_output)
        print("脉冲施加顺序为",scheme_result_output)

        ###-----计算系统在演化时间t内采取不同的控制方案时对应的酉演化矩阵-----###
        uni_test=cal_Uni_in_ctrled_system(H_matrix_input,scheme,dim,evolve_t)
        uni_con=cal_Uni_in_ctrled_system(H_matrix_input,scheme_con,dim,evolve_t)

        ###-----计算不同控制方案对测试态的态保持效果-----###
        zero_mat = np.zeros((2 ** dim, 2 ** dim))
        Eff1 = []
        Eff2 = []

        for item in range(test_state_num):
            state_T1 = np.dot(np.dot(uni_test.T.conj(), state_lab[item]), uni_test)
            state_T2 = np.dot(np.dot(uni_con.T.conj(), state_lab[item]), uni_con)

            eff1 = metric_func(state_T1, state_lab[item]) / metric_func(state_T1, zero_mat)
            eff2 = metric_func(state_T2, state_lab[item]) / metric_func(state_T2, zero_mat)

            Eff1.append(eff1)
            Eff2.append(eff2)
        meanerr1.append(np.mean(Eff1))
        meanerr2.append(np.mean(Eff2))



if code_ctrl_config in [1,3]:
    data_dict[f'relative_error'] = guolvwucha
    data_dict[f'relative_error_sec']=guolvwucha_sec
    data_dict[f'estimated result']=estimate_result
    print("平均相对误差",np.mean(guolvwucha))
    print("平均相对误差-二阶修正",np.mean(guolvwucha_sec))

if code_ctrl_config in [2,3]:
    data_dict[f'sepcial_DD_error']=meanerr1
    data_dict[f'XY4like_DD_error']=meanerr2
    print("平均态保持误差-实验组",np.mean(meanerr1))
    print("平均态保持误差-对照组（XY4）",np.mean(meanerr2))


np.savez('30bit_simu_data_beta.npz', **data_dict)
print("所有数据已保存到 30bit_simu_data_beta.npz")