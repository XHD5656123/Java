from collections import defaultdict
import os
import numpy as np

def knn():
    n, m, k = map(int, input().split())
    node_type_dict = {'RSG': 0, 'ASG': 1, 'CSG': 2}
    node_type_dict_reverse = {0: 'RSG', 1: 'ASG', 2: 'CSG'}
    node_feat = np.zeros((n,11))
    edges = defaultdict(set)

    for i in range(m):
        tmp_n1,tmp_n2 = map(int, input().strip().split())
        edges[tmp_n1-1].add(tmp_n2-1)
        edges[tmp_n2-1].add(tmp_n1-1)
        # 无向图
    
    target_idx = -1
    node_type_list = []

    for idx in range(n):
        tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, node_type = map(str,(input().strip().split()))
        idx1, device_type,n_slot,n_router,n_port,n_mac = map(int,[tmp1, tmp2, tmp3, tmp4, tmp5, tmp6])
        node_type_list.append(node_type)
        if node_type == 'unknown':
            target_idx = idx
        # node_feat[idx][device_type-1] = 1
        if device_type == 1:
            node_feat[idx][0] = 1

        if device_type == 2:
            node_feat[idx][1] = 1

        if device_type == 3:
            node_feat[idx][2] = 1
        # node_feat[idx][3:7] = np.array([n_slot,n_router,n_port,n_mac])
        node_feat[idx][3] = n_slot
        node_feat[idx][4] = n_router
        node_feat[idx][5] = n_port
        node_feat[idx][6] = n_mac

    for idx in range(n):
        node_feat[idx][7:11] = np.round(np.mean(node_feat[[item for item in edges[idx]]][:,3:7], axis=0), 2)

    eucl_dict = np.linalg.norm(node_feat - node_feat[target_idx], axis=1)

    vote_res = [0,0,0]
    argsort_res = np.array([item for item in np.argsort(eucl_dict) if item != target_idx])
    for idx in argsort_res[:k]:
        vote_res[node_type_dict[node_type_list[idx]]] += 1
    if vote_res[0] >= vote_res[1] and vote_res[0] >= vote_res[2]:
        print(target_idx+1, 'RSG')
    elif vote_res[1] >= vote_res[2] and vote_res[1] > vote_res[0]:
        print(target_idx+1, 'ASG')
    elif vote_res[2] > vote_res[0] and vote_res[2] > vote_res[1]:
        print(target_idx+1, 'CSG')


    




if __name__ == '__main__':
    print('knn.py is being run directly')
    knn()

# 输入
# 7 6 1
# 1 2
# 1 3
# 1 4
# 3 6
# 3 7
# 4 5
# 1 1 5 8 10 3 RSG
# 2 3 12 10 11 7 CSG
# 3 2 4 1 6 10 unknown
# 4 2 4 1 6 10 ASG
# 5 3 12 10 11 7 CSG
# 6 3 12 10 11 7 CSG
# 7 3 12 10 11 7 CSG

# 输出
# 3 ASG
