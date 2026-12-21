![alt text](image.png)


![alt text](image-1.png)

五、建议记住的通用模板

其实卷积和池化都可以使用同一个四层循环模板。

for i in range(输出行数):
    for j in range(输出列数):

        for a in range(窗口高度):
            for b in range(窗口宽度):

                row = i * stride + a
                col = j * stride + b

                value = input_mat[row][col]

其中 stride 就是步长。

在这个模板的基础上，只需要修改内部的计算方式：

# 卷积
total += value * kernel[a][b]
# 最大池化
if value > max_value:
    max_value = value
# 平均池化
total += value
count += 1

记忆口诀：

外面两层 for：控制窗口滑动。

里面两层 for：遍历窗口内部。

卷积：乘完再加。

最大池化：比较大小。

平均池化：求和再除。

掌握这个四层循环模板之后，就算考试时忘记了 NumPy 的各种函数，也能用最基础的 Python 语法把卷积和池化写出来。





当然可以！这段代码主要分为两个操作：卷积（Convolution）和池化（Pooling）。

按照你之前的学习习惯，我们尽量不用 `flatten()`、`np.sum()`、`np.max()`、`np.mean()` 和复杂的切片，全部拆成基础的 `for` 循环、`if` 判断和加减乘除。

# 一、卷积操作（Convolution）

你的原始矩阵和卷积核：

Python

运行

```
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
```

## 1. 卷积到底在做什么？

简单来说，就是让卷积核在原始矩阵上不断滑动，每次将对应位置的数字相乘，然后相加。

### 卷积滑动演示

Step 1 / 8

Input matrix

1

2

3

4

5

6

7

8

9

10

11

12

13

14

15

# ×

Kernel

1

0

0

1

Output

6

?

?

?

?

?

?

?

1×1+2×0+4×0+5×1=61\times1+2\times0+4\times0+5\times1=61×1+2×0+4×0+5×1=6

i = 0，j = 0

上一步

下一步

## 2. 为什么卷积结果是 4 行 2 列？

Python

运行

```
conv_res = np.zeros((m-k+1, n-k+1))
```

因为原始矩阵是 5 行 3 列，卷积核是 2 行 2 列，步长为 1，没有填充（padding）。

Python

运行

```
conv_m = m - k + 1  # 5 - 2 + 1 = 4
conv_n = n - k + 1  # 3 - 2 + 1 = 2
```

所以提前创建一个 4 行 2 列的矩阵，用来存储卷积结果。

## 3. 傻瓜式写法

原来的代码：

Python

运行

```
for i in range(conv_res.shape[0]):
    for j in range(conv_res.shape[1]):
        conv_res[i,j] = np.sum(
            input_mat[i:i+k,j:j+k].flatten()
            * kernel.flatten()
        )
```

改成四层 `for` 循环：

Python

运行

```
conv_m = m - k + 1
conv_n = n - k + 1

conv_res = np.zeros((conv_m, conv_n))

for i in range(conv_m):
    for j in range(conv_n):

        total = 0

        for a in range(k):
            for b in range(k):

                x = input_mat[i+a][j+b]
                y = kernel[a][b]

                total += x * y

        conv_res[i][j] = total

print(conv_res)
```

这里四个循环变量分别表示：

|
变量

|

含义

|
| --- | --- |
|

`i`

|

卷积核左上角所在的行

|
|

`j`

|

卷积核左上角所在的列

|
|

`a`

|

卷积核内部的行

|
|

`b`

|

卷积核内部的列

|
|

`i+a`

|

对应原始矩阵的行

|
|

`j+b`

|

对应原始矩阵的列

|

当 `i = 0, j = 0` 时，内层循环的执行过程如下：

|
a

|

b

|

x

|

y

|

x * y

|

total

|
| --- | --- | --- | --- | --- | --- |
|

0

|

0

|

1

|

1

|

1

|

1

|
|

0

|

1

|

2

|

0

|

0

|

1

|
|

1

|

0

|

4

|

0

|

0

|

1

|
|

1

|

1

|

5

|

1

|

5

|

6

|

最终：

Python

运行

```
conv_res[0][0] = 6
```

遍历结束后输出：

```
[[ 6.  8.]
 [12. 14.]
 [18. 20.]
 [24. 26.]]
```

# 二、池化操作（Pooling）

池化比卷积更加简单，不需要卷积核相乘，只需要从一个区域内取最大值或者平均值。

你的代码使用的是：

Python

运行

```
pooling_type = 1
```

其中 `1` 表示最大池化，`0` 表示平均池化。池化窗口大小为 2×2，步长为 2。

Max PoolingAverage Pooling

Convolution output

6

8

12

14

18

20

24

26

Pooling output

# 14

# 26

max(6,8,12,14)=14max(6,8,12,14)=14max(6,8,12,14)=14

max(18,20,24,26)=26max(18,20,24,26)=26max(18,20,24,26)=26

## 1. 为什么池化结果这样初始化？

原来的代码：

Python

运行

```
pooling_res = np.zeros((
    (conv_res.shape[0]-1)//2+1,
    (conv_res.shape[1]-1)//2+1
))
```

可以简化为：

Python

运行

```
pool_m = (conv_m + 1) // 2
pool_n = (conv_n + 1) // 2

pooling_res = np.zeros((pool_m, pool_n))
```

因为每次移动两个位置，所以输出的行数和列数都是原来的一半，遇到奇数则向上取整。

|
卷积结果行数

|

池化结果行数

|
| --- | --- |
|

2

|

1

|
|

3

|

2

|
|

4

|

2

|
|

5

|

3

|
|

6

|

3

|

这是你原代码采用的规则：即使边缘不足 2×2，也要参与池化计算。

## 2. 最大池化的傻瓜式写法

不使用 `np.max()`：

Python

运行

```
for i in range(pool_m):
    for j in range(pool_n):

        max_value = conv_res[i*2][j*2]

        for a in range(2):
            for b in range(2):

                row = i * 2 + a
                col = j * 2 + b

                if row < conv_m and col < conv_n:

                    value = conv_res[row][col]

                    if value > max_value:
                        max_value = value

        pooling_res[i][j] = max_value
```

这里需要特别理解：

Python

运行

```
row = i * 2 + a
col = j * 2 + b
```

卷积时使用的是 `i+a` 和 `j+b`，因为卷积的步长是 1。

池化时使用的是 `i*2+a` 和 `j*2+b`，因为池化的步长是 2。

另外，最大值不能随便初始化为 0，因为矩阵中的数字可能全部是负数，所以这里用窗口的第一个元素作为初始最大值。

## 3. 平均池化的傻瓜式写法

不使用 `np.mean()`：

Python

运行

```
for i in range(pool_m):
    for j in range(pool_n):

        total = 0
        count = 0

        for a in range(2):
            for b in range(2):

                row = i * 2 + a
                col = j * 2 + b

                if row < conv_m and col < conv_n:

                    total += conv_res[row][col]
                    count += 1

        pooling_res[i][j] = total / count
```

为什么要设置 `count`，而不是直接除以 4？

因为边缘的池化窗口可能不足四个元素，需要按照实际元素数量计算平均值。

# 三、完整的傻瓜式代码（推荐）

下面保留你的变量名称和整体结构，只使用 NumPy 创建矩阵，其余计算全部使用基础的 Python 语法。

Python

运行

```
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
```

当 `pooling_type = 1` 时，预期输出：

```
[[ 6.  8.]
 [12. 14.]
 [18. 20.]
 [24. 26.]]

max pooling result: [[14.]
                     [26.]]
```

当 `pooling_type = 0` 时，预期输出：

```
[[ 6.  8.]
 [12. 14.]
 [18. 20.]
 [24. 26.]]

average pooling result: [[10.]
                         [22.]]
```

这份代码保留了原来的边缘池化规则和步长设置，按照原代码逻辑改写，未实际运行测试。

# 四、卷积和池化的核心区别

|
对比

|

卷积

|

最大池化

|

平均池化

|
| --- | --- | --- | --- |
|

核心操作

|

对应相乘再相加

|

找最大值

|

求平均值

|
|

是否需要卷积核权重

|

是

|

否

|

否

|
|

本题步长

|

1

|

2

|

2

|
|

窗口大小

|

k×k

|

2×2

|

2×2

|
|

循环层数（展开写法）

|

4

|

4

|

4

|
|

本题输出大小

|

4×2

|

2×1

|

2×1

|

# 五、建议记住的通用模板

其实卷积和池化都可以使用同一个四层循环模板。

Python

运行

```
for i in range(输出行数):
    for j in range(输出列数):

        for a in range(窗口高度):
            for b in range(窗口宽度):

                row = i * stride + a
                col = j * stride + b

                value = input_mat[row][col]
```

其中 `stride` 就是步长。

在这个模板的基础上，只需要修改内部的计算方式：

Python

运行

```
# 卷积
total += value * kernel[a][b]
```

Python

运行

```
# 最大池化
if value > max_value:
    max_value = value
```

Python

运行

```
# 平均池化
total += value
count += 1
```

记忆口诀：

* 外面两层 `for`：控制窗口滑动。

* 里面两层 `for`：遍历窗口内部。

* 卷积：乘完再加。

* 最大池化：比较大小。

* 平均池化：求和再除。

掌握这个四层循环模板之后，就算考试时忘记了 NumPy 的各种函数，也能用最基础的 Python 语法把卷积和池化写出来。
