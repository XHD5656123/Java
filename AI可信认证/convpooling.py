import os
import numpy as np
m=5 
n=3 
k=2 
pooling_type = 1
input_mat = np.array([[1,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15]])
kernel = np.array([[1,0],[0,1]])

conv_res = np.zeros((m-k+1,n-k+1),)
for i in range(conv_res.shape[0]):
    for j in range(conv_res.shape[1]):
        conv_res[i,j] = np.sum((input_mat[i:i+k,j:j+k].flatten())*(kernel.flatten()))
print(conv_res)

pooling_res = np.zeros(((conv_res.shape[0]-1)//2+1,(conv_res.shape[1]-1)//2+1),)
for i in range(pooling_res.shape[0]):
    for j in range(pooling_res.shape[1]):
        if pooling_type == 1:
            pooling_res[i,j] = np.max(conv_res[i*2:i*2+2,j*2:j*2+2])
        elif pooling_type == 0:
            pooling_res[i,j] = np.mean(conv_res[i*2:i*2+2,j*2:j*2+2])

if pooling_type == 1:
    print('max pooling result:',pooling_res)
if pooling_type == 0:
    print('average pooling result:',pooling_res)



import numpy as np

m = 5
n = 3
k = 2

# 1表示最大池化，0表示平均池化
pooling_type = 1

input_mat = np.array([
    [1,  2,  3],
    [4,  5,  6],
    [7,  8,  9],
    [10, 11, 12],
    [13, 14, 15]
])

kernel = np.array([
    [1, 0],
    [0, 1]
])


# ============================
# 1. 卷积操作
# ============================

# 计算卷积结果的行数和列数
conv_m = m - k + 1
conv_n = n - k + 1

conv_res = np.zeros((conv_m, conv_n))

# 遍历卷积核的每一个滑动位置
for i in range(conv_m):
    for j in range(conv_n):

        total = 0

        # 遍历卷积核内部的每一个元素
        for a in range(k):
            for b in range(k):

                x = input_mat[i+a][j+b]
                y = kernel[a][b]

                total += x * y

        # 保存卷积结果
        conv_res[i][j] = total

print(conv_res)


# ============================
# 2. 池化操作
# ============================

# 计算池化结果的行数和列数
pool_m = (conv_m + 1) // 2
pool_n = (conv_n + 1) // 2

pooling_res = np.zeros((pool_m, pool_n))

# 遍历每一个池化窗口
for i in range(pool_m):
    for j in range(pool_n):

        total = 0
        count = 0

        max_value = conv_res[i*2][j*2]

        # 遍历2×2窗口内部的元素
        for a in range(2):
            for b in range(2):

                row = i * 2 + a
                col = j * 2 + b

                # 防止数组索引越界
                if row < conv_m and col < conv_n:

                    value = conv_res[row][col]

                    # 计算总和
                    total += value

                    # 统计元素数量
                    count += 1

                    # 寻找最大值
                    if value > max_value:
                        max_value = value

        # 最大池化
        if pooling_type == 1:
            pooling_res[i][j] = max_value

        # 平均池化
        elif pooling_type == 0:
            pooling_res[i][j] = total / count


# ============================
# 3. 输出结果
# ============================

if pooling_type == 1:
    print('max pooling result:', pooling_res)

if pooling_type == 0:
    print('average pooling result:', pooling_res)