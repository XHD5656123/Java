现在这份代码已经是一个完整的 KNN（K 近邻分类）算法了。前面我们已经讲过了独热编码、自身属性和邻居属性的构造，这次重点讲解后半部分，尤其是 `np.linalg.norm`、`np.argsort` 和投票机制。

最后，我会给你一份完整的傻瓜式代码，尽量使用基础的 `for`、`if`、列表和字典，让每一步都能看懂。

# 一、整个算法的思路

这道题实际上是把图结构和 KNN 分类算法结合起来。

① 读取数据

节点信息、边信息、K 值

② 构造特征向量

3 个设备类型 + 4 个自身属性 + 4 个邻居平均属性

③ 计算欧氏距离

未知节点与所有节点的距离

④ 距离排序

排除未知节点自身，选取最近的 K 个节点

⑤ 分类投票

统计 RSG、ASG、CSG 的票数

⑥ 输出预测结果

# 3 ASG

需要注意的是，这道题中有两种不同的「邻居」。

* 图中的邻居：通过边直接相连的节点，用来构造特征。

* KNN 中的邻居：通过欧氏距离找到的最相似的节点，用来预测分类。

这两种邻居不一定是同一个节点。

# 二、逐行讲解剩余代码

## 1. 计算邻居节点的平均属性

Python

运行

```
for idx in range(n):
    node_feat[idx][7:11] = np.round(
        np.mean(
            node_feat[[item for item in edges[idx]]][:, 3:7],
            axis=0
        ), 2
    )
```

经过前面的特征构造，最终得到的 `node_feat` 如下：

![](data\:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20370%20224%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Ctext%20x%3D%2215%22%20y%3D%2258%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E5%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E8%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E3%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E9.33%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E7.67%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%2243%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%2257%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E9%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%2282%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E2%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E12%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E11%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E7%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E5%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E8%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%2267%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%2281%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E3%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%22106%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E3%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E9.67%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E9.33%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10.67%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%2291%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%22105%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E5.67%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%22130%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E8.5%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E9%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10.5%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%22115%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%22129%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E5%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%22154%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E5%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E12%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E11%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E7%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%22139%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%22153%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%22178%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E12%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E11%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E7%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%22163%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%22177%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Ctext%20x%3D%2215%22%20y%3D%22202%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E7%3C%2Ftext%3E%3Crect%20x%3D%2230%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2244.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2260.5%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2274.75%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E0%3C%2Ftext%3E%3Crect%20x%3D%2291%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22105.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22121.5%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22135.75%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E12%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22166.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Crect%20x%3D%22182.5%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22196.75%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E11%3C%2Ftext%3E%3Crect%20x%3D%22213%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22227.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E7%3C%2Ftext%3E%3Crect%20x%3D%22243.5%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22257.75%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E4%3C%2Ftext%3E%3Crect%20x%3D%22274%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22288.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E1%3C%2Ftext%3E%3Crect%20x%3D%22304.5%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22318.75%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E6%3C%2Ftext%3E%3Crect%20x%3D%22335%22%20y%3D%22187%22%20width%3D%2228.5%22%20height%3D%2222%22%20rx%3D%222%22%20fill%3D%22%23F8E7C9%22%2F%3E%3Ctext%20x%3D%22349.25%22%20y%3D%22201%22%20font-size%3D%229.5%22%20text-anchor%3D%22middle%22%20fill%3D%22%23334155%22%3E10%3C%2Ftext%3E%3Ctext%20x%3D%2244.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E0%3C%2Ftext%3E%3Ctext%20x%3D%2274.75%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E1%3C%2Ftext%3E%3Ctext%20x%3D%22105.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E2%3C%2Ftext%3E%3Ctext%20x%3D%22135.75%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E3%3C%2Ftext%3E%3Ctext%20x%3D%22166.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E4%3C%2Ftext%3E%3Ctext%20x%3D%22196.75%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E5%3C%2Ftext%3E%3Ctext%20x%3D%22227.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E6%3C%2Ftext%3E%3Ctext%20x%3D%22257.75%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E7%3C%2Ftext%3E%3Ctext%20x%3D%22288.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E8%3C%2Ftext%3E%3Ctext%20x%3D%22318.75%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E9%3C%2Ftext%3E%3Ctext%20x%3D%22349.25%22%20y%3D%2235%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E10%3C%2Ftext%3E%3Ctext%20x%3D%2275%22%20y%3D%2215%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E8%AE%BE%E5%A4%87%E7%B1%BB%E5%9E%8B%3C%2Ftext%3E%3Ctext%20x%3D%22181%22%20y%3D%2215%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E8%87%AA%E8%BA%AB%E5%B1%9E%E6%80%A7%3C%2Ftext%3E%3Ctext%20x%3D%22303%22%20y%3D%2215%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E9%82%BB%E5%B1%85%E5%B9%B3%E5%9D%87%E5%B1%9E%E6%80%A7%3C%2Ftext%3E%3Crect%20x%3D%2228%22%20y%3D%2289%22%20width%3D%22338%22%20height%3D%2226%22%20rx%3D%223%22%20stroke%3D%22%233979C5%22%20stroke-width%3D%221.8%22%20fill%3D%22none%22%2F%3E%3C%2Fsvg%3E)蓝框标出待预测的节点 3。整个数组的 shape 为 (7, 11)。

这一步的傻瓜式写法就是分别对四个属性累加，再除以邻居数量：

Python

运行

```
for idx in range(n):

    sum_slot = 0
    sum_router = 0
    sum_port = 0
    sum_mac = 0
    count = 0

    for neighbor in edges[idx]:

        sum_slot += node_feat[neighbor][3]
        sum_router += node_feat[neighbor][4]
        sum_port += node_feat[neighbor][5]
        sum_mac += node_feat[neighbor][6]

        count += 1

    if count > 0:
        node_feat[idx][7] = round(sum_slot / count, 2)
        node_feat[idx][8] = round(sum_router / count, 2)
        node_feat[idx][9] = round(sum_port / count, 2)
        node_feat[idx][10] = round(sum_mac / count, 2)
```

## 2. 计算欧氏距离

原代码：

Python

运行

```
eucl_dict = np.linalg.norm(
    node_feat - node_feat[target_idx],
    axis=1
)
```

这是 KNN 算法最核心的一步。

### ① `node_feat[target_idx]`

因为未知节点是节点 3，所以：

Python

运行

```
target_idx = 2
```

Python

运行

```
node_feat[target_idx]
```

取出来的是：

Python

运行

```
[0, 1, 0, 4, 1, 6, 10, 9.67, 9.33, 10.67, 5.67]
```

它的形状是 `(11,)`。

### ② `node_feat - node_feat[target_idx]`

这里利用了 NumPy 的广播机制（Broadcasting）。

简单来说，就是让 `node_feat` 的每一行，都减去未知节点的特征。

![](data\:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20182%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%226%22%20y%3D%2213%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2225%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%201%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%2225%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%2213%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%2225%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%2225%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%2213%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%2225%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%2234%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2246%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%202%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%2246%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%2234%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%2246%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%2246%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%2234%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%2246%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%2255%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2267%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%2267%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%2255%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%2267%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%2267%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%2255%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%2267%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E5%85%A8%E4%B8%BA%200%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%2276%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2288%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%204%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%2288%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%2276%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%2288%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%2288%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%2276%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%2288%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%2297%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%22109%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%205%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%22109%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%2297%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%22109%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%22109%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%2297%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%22109%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%22118%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%22130%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%206%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%22130%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%22118%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%22130%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%22130%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%22118%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%22130%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Crect%20x%3D%226%22%20y%3D%22139%22%20width%3D%22106%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23E5E7EB%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%22151%22%20font-size%3D%2210%22%20fill%3D%22%23334155%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%207%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22127%22%20y%3D%22151%22%20font-size%3D%2214%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E2%88%92%3C%2Ftext%3E%3Crect%20x%3D%22140%22%20y%3D%22139%22%20width%3D%2293%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23D9E8FA%22%2F%3E%3Ctext%20x%3D%22186%22%20y%3D%22151%22%20font-size%3D%2210%22%20fill%3D%22%232458A0%22%20text-anchor%3D%22middle%22%3E%E8%8A%82%E7%82%B9%203%20%E7%9A%84%E7%89%B9%E5%BE%81%3C%2Ftext%3E%3Ctext%20x%3D%22245%22%20y%3D%22151%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%3D%3C%2Ftext%3E%3Crect%20x%3D%22260%22%20y%3D%22139%22%20width%3D%2274%22%20height%3D%2217%22%20rx%3D%223%22%20fill%3D%22%23DCEFE1%22%2F%3E%3Ctext%20x%3D%22297%22%20y%3D%22151%22%20font-size%3D%2210%22%20fill%3D%22%2324563A%22%20text-anchor%3D%22middle%22%3E%E7%89%B9%E5%BE%81%E5%B7%AE%E5%80%BC%3C%2Ftext%3E%3Ctext%20x%3D%2259%22%20y%3D%22176%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E\(7%2C%2011\)%3C%2Ftext%3E%3Ctext%20x%3D%22186%22%20y%3D%22176%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E\(11%2C\)%3C%2Ftext%3E%3Ctext%20x%3D%22297%22%20y%3D%22176%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E\(7%2C%2011\)%3C%2Ftext%3E%3C%2Fsvg%3E)

例如节点 4 减去节点 3：

Python

运行

```
# 节点4
[0, 1, 0, 4, 1, 6, 10, 8.5, 9, 10.5, 5]

# 节点3
[0, 1, 0, 4, 1, 6, 10, 9.67, 9.33, 10.67, 5.67]

# 相减结果
[0, 0, 0, 0, 0, 0, 0, -1.17, -0.33, -0.17, -0.67]
```

### ③ `np.linalg.norm(..., axis=1)`

这里的 `norm` 就是计算向量的欧氏距离。

欧氏距离的公式：

d=(x1−y1)2+⋯+(x11−y11)2d=\sqrt{(x_1-y_1)^2+\cdots+(x_{11}-y_{11})^2}d=(x1−y1)2+⋯+(x11−y11)2

也就是三个操作：平方、求和、开根号。

`axis=1` 表示每一行单独计算，最终每个节点得到一个距离。

以节点 4 与节点 3 的距离为例

-1.17

平方

1.3689

-0.33

平方

0.1089

-0.17

平方

0.0289

-0.67

平方

0.4489

求和

1.9556

开根号

# 1.3984

前七个特征的差值都是 0，因此没有单独画出来。

### 傻瓜式写法

原来的一行代码：

Python

运行

```
eucl_dict = np.linalg.norm(node_feat - node_feat[target_idx], axis=1)
```

可以改成：

Python

运行

```
eucl_dict = []

for idx in range(n):

    distance = 0

    for j in range(11):

        x = node_feat[idx][j]
        y = node_feat[target_idx][j]

        diff = x - y

        distance += diff ** 2

    distance = distance ** 0.5

    eucl_dict.append(distance)
```

这里使用 `eucl_dict.append(distance)`，就是我们之前讲过的列表追加操作。

另外，虽然原代码把变量命名为 `eucl_dict`，但是它实际上不是字典，而是一个 NumPy 一维数组。改写之后则是一个普通列表。

叫 `distance_list` 会更加贴切。

## 3. 对距离进行排序

原代码：

Python

运行

```
argsort_res = np.array([
    item for item in np.argsort(eucl_dict)
    if item != target_idx
])
```

这行代码实际上做了三件事。

### ① `np.argsort()` 获取排序后的索引

先区分 `np.sort()` 和 `np.argsort()`。

假设：

Python

运行

```
a = np.array([8, 3, 0, 1, 6])
```

索引 0

8

索引 1

3

索引 2

0

索引 3

1

索引 4

6

np.sort(a)

返回排序后的数值

0

1

3

6

8

np.argsort(a)

返回排序后的原始索引

2

值：0

3

值：1

1

值：3

4

值：6

0

值：8

为什么这里要使用 `argsort()` 而不是 `sort()`？

因为我们不仅要知道距离是多少，还要知道这个距离对应的是哪个节点，才能获取该节点的类别。

### ② 排除未知节点自己

Python

运行

```
if item != target_idx
```

未知节点与自己的距离肯定是 0。

如果不排除它，那么距离最近的节点永远是它自己，这就失去了分类的意义。

### ③ 转换为 NumPy 数组

Python

运行

```
np.array(...)
```

其实这一步不是必须的，因为后面的切片 `[:k]`，普通 Python 列表也支持。

### 傻瓜式写法

可以先保留 `np.argsort()`，只把列表推导式展开：

Python

运行

```
sort_idx = np.argsort(eucl_dict)

argsort_res = []

for item in sort_idx:

    if item != target_idx:

        argsort_res.append(item)
```

如果连 `np.argsort()` 都不想使用，可以把距离和节点索引放在一起：

Python

运行

```
distance_list = []

for idx in range(n):

    if idx != target_idx:

        distance = eucl_dict[idx]

        distance_list.append([distance, idx])

distance_list.sort()
```

Python 对这种二维列表进行排序时，会先比较每个子列表的第一个元素，也就是距离；距离相同则比较第二个元素，也就是节点索引。

例如：

Python

运行

```
distance_list = [
    [8, 0],
    [3, 1],
    [1, 3],
    [6, 4]
]

distance_list.sort()
```

结果：

Python

运行

```
[
    [1, 3],
    [3, 1],
    [6, 4],
    [8, 0]
]
```

这样既完成了排序，也保留了节点索引。

## 4. 选取最近的 K 个节点并投票

原代码：

Python

运行

```
vote_res = [0, 0, 0]

for idx in argsort_res[:k]:
    vote_res[node_type_dict[node_type_list[idx]]] += 1
```

这里最难理解的是多层嵌套索引：

Python

运行

```
vote_res[node_type_dict[node_type_list[idx]]] += 1
```

先看前面定义的两个变量：

Python

运行

```
node_type_dict = {
    'RSG': 0,
    'ASG': 1,
    'CSG': 2
}
```

Python

运行

```
node_type_list = [
    'RSG',
    'CSG',
    'unknown',
    'ASG',
    'CSG',
    'CSG',
    'CSG'
]
```

假设距离最近的是节点 4，对应索引 `idx = 3`。

`idx = 3`

最近节点的索引

`node_type_list[3]` 'ASG'

`node_type_dict['ASG']` 1

`vote_res[1] += 1`

RSG

# 0

ASG

# 1

CSG

# 0

### 第一种改法：拆开嵌套索引

Python

运行

```
vote_res = [0, 0, 0]

for idx in argsort_res[:k]:

    node_type = node_type_list[idx]

    type_id = node_type_dict[node_type]

    vote_res[type_id] += 1
```

### 第二种改法：直接使用 if 判断

这种更加容易理解，甚至不需要 `node_type_dict`。

Python

运行

```
RSG_count = 0
ASG_count = 0
CSG_count = 0

for i in range(k):

    idx = argsort_res[i]

    node_type = node_type_list[idx]

    if node_type == 'RSG':
        RSG_count += 1

    if node_type == 'ASG':
        ASG_count += 1

    if node_type == 'CSG':
        CSG_count += 1
```

我建议你先使用第二种，逻辑最直观。

## 5. 判断最终的分类结果

原代码：

Python

运行

```
if vote_res[0] >= vote_res[1] and vote_res[0] >= vote_res[2]:
    print(target_idx+1, 'RSG')

elif vote_res[1] >= vote_res[2] and vote_res[1] > vote_res[0]:
    print(target_idx+1, 'ASG')

elif vote_res[2] > vote_res[0] and vote_res[2] > vote_res[1]:
    print(target_idx+1, 'CSG')
```

这里不仅仅是在比较谁的票数最多，还包含了平票处理规则。

平票时的优先级为：

RSG>ASG>CSG\text{RSG} > \text{ASG} > \text{CSG}RSG>ASG>CSG

|
RSG 票数

|

ASG 票数

|

CSG 票数

|

预测结果

|
| --- | --- | --- | --- |
|

3

|

1

|

1

|

RSG

|
|

1

|

3

|

1

|

ASG

|
|

1

|

1

|

3

|

CSG

|
|

2

|

2

|

1

|

RSG

|
|

1

|

2

|

2

|

ASG

|
|

2

|

1

|

2

|

RSG

|
|

1

|

1

|

1

|

RSG

|

改成容易理解的写法：

Python

运行

```
result = 'RSG'
max_count = RSG_count

if ASG_count > max_count:
    result = 'ASG'
    max_count = ASG_count

if CSG_count > max_count:
    result = 'CSG'
    max_count = CSG_count

print(target_idx + 1, result)
```

这里先默认 RSG 获胜，只有其他类别的票数严格大于当前最大票数时，才更换结果。

因此平票优先级与原代码一致。

# 三、完整的傻瓜式代码

下面保留你的变量命名和整体结构，去掉复杂的 NumPy 操作、列表推导式、多层嵌套索引，甚至可以完全不导入 NumPy。

Python

运行

```
from collections import defaultdict


def knn():

    # ==============================
    # 1. 读取节点数、边数、K值
    # ==============================

    n, m, k = map(int, input().split())

    # 创建 n 行 11 列的全零列表
    node_feat = []

    for i in range(n):
        node_feat.append([0] * 11)

    edges = defaultdict(set)

    # ==============================
    # 2. 构建无向图
    # ==============================

    for i in range(m):

        tmp_n1, tmp_n2 = map(int, input().split())

        edges[tmp_n1 - 1].add(tmp_n2 - 1)
        edges[tmp_n2 - 1].add(tmp_n1 - 1)

    # ==============================
    # 3. 读取节点信息
    # ==============================

    target_idx = -1
    node_type_list = []

    for idx in range(n):

        tmp = input().strip().split()

        idx1 = int(tmp[0])
        device_type = int(tmp[1])
        n_slot = int(tmp[2])
        n_router = int(tmp[3])
        n_port = int(tmp[4])
        n_mac = int(tmp[5])
        node_type = tmp[6]

        node_type_list.append(node_type)

        # 找到需要预测的节点
        if node_type == 'unknown':
            target_idx = idx

        # 设备类型独热编码
        if device_type == 1:
            node_feat[idx][0] = 1

        if device_type == 2:
            node_feat[idx][1] = 1

        if device_type == 3:
            node_feat[idx][2] = 1

        # 存储节点自身的四个属性
        node_feat[idx][3] = n_slot
        node_feat[idx][4] = n_router
        node_feat[idx][5] = n_port
        node_feat[idx][6] = n_mac

    # ==============================
    # 4. 计算邻居节点的平均属性
    # ==============================

    for idx in range(n):

        sum_slot = 0
        sum_router = 0
        sum_port = 0
        sum_mac = 0

        count = 0

        for neighbor in edges[idx]:

            sum_slot += node_feat[neighbor][3]
            sum_router += node_feat[neighbor][4]
            sum_port += node_feat[neighbor][5]
            sum_mac += node_feat[neighbor][6]

            count += 1

        if count > 0:

            node_feat[idx][7] = round(sum_slot / count, 2)
            node_feat[idx][8] = round(sum_router / count, 2)
            node_feat[idx][9] = round(sum_port / count, 2)
            node_feat[idx][10] = round(sum_mac / count, 2)

    # ==============================
    # 5. 计算欧氏距离
    # ==============================

    distance_list = []

    for idx in range(n):

        # 跳过未知节点自己
        if idx == target_idx:
            continue

        distance = 0

        # 遍历11个特征
        for j in range(11):

            x = node_feat[idx][j]
            y = node_feat[target_idx][j]

            diff = x - y

            distance += diff ** 2

        # 开根号
        distance = distance ** 0.5

        # 同时保存距离和节点索引
        distance_list.append([distance, idx])

    # ==============================
    # 6. 按照距离从小到大排序
    # ==============================

    distance_list.sort()

    # ==============================
    # 7. 取最近的K个节点进行投票
    # ==============================

    RSG_count = 0
    ASG_count = 0
    CSG_count = 0

    for i in range(k):

        # 获取第i近的节点索引
        idx = distance_list[i][1]

        # 获取节点类别
        node_type = node_type_list[idx]

        if node_type == 'RSG':
            RSG_count += 1

        if node_type == 'ASG':
            ASG_count += 1

        if node_type == 'CSG':
            CSG_count += 1

    # ==============================
    # 8. 找出票数最多的类别
    # ==============================

    result = 'RSG'
    max_count = RSG_count

    if ASG_count > max_count:
        result = 'ASG'
        max_count = ASG_count

    if CSG_count > max_count:
        result = 'CSG'
        max_count = CSG_count

    # 输出预测结果
    print(target_idx + 1, result)


if __name__ == '__main__':
    knn()
```

对于你提供的输入，这份代码的预期输出为：

```
3 ASG
```

# 四、模拟整个 KNN 的运行过程

下面可以调整 K 值，观察最近邻居和投票结果是如何变化的。

### KNN 分类模拟器

K = 1

1

2

3

4

5

6

待预测节点：节点 3（unknown）

距离排序后的结果

节点 4 · ASG

1.40

节点 1 · RSG

13.21

节点 2 · CSG

14.57

节点 5 · CSG

17.97

节点 6 · CSG

17.97

节点 7 · CSG

17.97

绿色代表被选中参与投票的 K 个节点。

投票结果

RSG

# 0

票

ASG

# 1

票

CSG

# 0

票

最终输出

# 3 ASG

平票优先级：RSG > ASG > CSG

# 五、原代码与傻瓜式代码对照总结

|
功能

|

原代码

|

傻瓜式写法

|
| --- | --- | --- |
|

创建二维数组

|

`np.zeros()`

|

`for` + `append()`

|
|

独热编码

|

`device_type-1`

|

`if` 判断

|
|

存储自身属性

|

`[3:7]` 切片

|

逐个赋值

|
|

获取邻居

|

列表推导式

|

`for` 循环

|
|

计算平均值

|

`np.mean()`

|

累加后除以数量

|
|

保留小数

|

`np.round()`

|

`round()`

|
|

计算欧氏距离

|

`np.linalg.norm()`

|

循环、平方、累加、开根号

|
|

获取排序索引

|

`np.argsort()`

|

保存距离和索引后 `sort()`

|
|

排除自身

|

列表推导式 + `if`

|

`if` + `continue`

|
|

分类投票

|

字典嵌套索引

|

`if` + 计数器

|
|

判断类别

|

多条件比较

|

逐个更新最大值

|

另外，我在改写时做了几个小调整，你需要注意：

* 删除了 `print('knn.py is being run directly')`，因为在线判题系统通常要求严格匹配输出，多打印一行可能导致答案错误。

* 没有邻居的节点，其邻居平均属性保持为 0，避免出现 `NaN`。

* 距离相同时，优先选择索引较小的节点。原来的 `np.argsort()` 默认不保证这种平局顺序。

* 沿用了原代码的假设：节点按编号顺序输入，只有一个 `unknown` 节点，且 K 不超过已知节点的数量。

* 完整代码是根据逻辑改写的，未实际运行测试。

# 六、建议重点记住的 KNN 算法模板

如果是为了学习算法或者准备编程考试，其实你不需要背下整道题。前面的特征构造会随着题目变化，但后面的 KNN 核心逻辑基本不变。

Python

运行

```
# 1. 计算距离
distance_list = []

for i in range(n):

    if i == target_idx:
        continue

    distance = 0

    for j in range(feature_num):
        distance += (data[i][j] - data[target_idx][j]) ** 2

    distance = distance ** 0.5

    distance_list.append([distance, i])

# 2. 距离排序
distance_list.sort()

# 3. 最近的K个节点投票
vote = {}

for i in range(k):

    idx = distance_list[i][1]
    label = labels[idx]

    if label not in vote:
        vote[label] = 0

    vote[label] += 1

# 4. 找到票数最多的类别
result = None
max_count = -1

for label in vote:

    if vote[label] > max_count:
        max_count = vote[label]
        result = label
```

这个通用模板在平票时保留最先进入字典的类别，如果题目规定了平票优先级，则需要单独处理。

KNN 的核心口诀：算距离、排顺序、取前 K、数票数。

NumPy 只是帮助你把这些循环压缩成更短、通常也更高效的代码，并没有改变算法本身。
