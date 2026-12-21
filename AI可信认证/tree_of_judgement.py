import os
import numpy as np

# 决策树算法之增益计算
def information_gain(feat_n = 0):
    # K为训练集类别数，为2
    # D为训练集样本数
    D = n
    C_0 = np.sum(df[:, -1] == 0)
    C_1 = np.sum(df[:, -1] == 1)
    H_D = 0
    if C_0 > 0:
        H_D -= (C_0 / D) * np.log2(C_0 / D)
    if C_1 > 0:
        H_D -= (C_1 / D) * np.log2(C_1 / D)

    # 计算特征feat_n的条件熵
    # D_00 = np.sum(df[df[:, feat_n] == 0,-1] == 0)  # 特征feat_n为0的样本数
    # D_01 = np.sum(df[df[:, feat_n] == 0,-1] == 1)  # 特征feat_n为0的正例数
    # D_10 = np.sum(df[df[:, feat_n] == 1,-1] == 0)  # 特征feat_n为1的样本数
    # D_11 = np.sum(df[df[:, feat_n] == 1,-1] == 1)  # 特征feat_n为1的正例数

    D_00 = 0
    for row in df:
        if row[feat_n] == 0:
            if row[-1] == 0:
                D_00 += 1

    D_01 = 0
    for row in df:
        if row[feat_n] == 0:
            if row[-1] == 1:
                D_01 += 1

    D_10 = 0
    for row in df:
        if row[feat_n] == 1:
            if row[-1] == 0:
                D_10 += 1

    D_11 = 0
    for row in df:
        if row[feat_n] == 1:
            if row[-1] == 1:
                D_11 += 1

    D_0 = D_00 + D_01
    D_1 = D_10 + D_11

    H_DA = 0
    if D_0 > 0:
        if D_00 > 0:
            H_DA -= D_0/D * D_00/D_0 *np.log2(D_00/D_0)
        if D_01 > 0:
            H_DA -= D_0/D * D_01/D_0 *np.log2(D_01/D_0)
    if D_1 > 0:
        if D_10 > 0:
            H_DA -= D_1/D * D_10/D_1 *np.log2(D_10/D_1)
        if D_11 > 0:
            H_DA -= D_1/D * D_11/D_1 *np.log2(D_11/D_1)

    G_DA = H_D - H_DA

    return G_DA

if __name__ == '__main__':
    print('tree_of_judgement.py is being run directly')
    n = int(input().strip())
    # print(n)
    df = []
    for _ in range(n):
        df.append(list(map(int,input().strip().split())))
    df = np.array(df)
    # print(df)
    res = np.array([])
    for i in range(df.shape[1]-1):
        res = np.append(res, information_gain(i))
    res = np.round(res, 2)
    max_index = np.argmax(res)
    print(max_index, res[max_index])
# 输入
# 6
# 1 1 0 1 1 0
# 1 0 0 1 1 1
# 0 1 0 0 1 1
# 0 1 0 1 0 0
# 0 1 0 0 0 0
# 0 0 0 1 0 0

# 输出
# 4 0.46
# 5个特征信息增益依次为XXX，第五个为最大，所以索引为4





