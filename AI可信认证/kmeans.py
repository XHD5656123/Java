import os
import numpy as np
nodes = [[0,1],[1,2],[3,1],[6,7],[9,10],[4,5],[5,4]]
center = [[1,1],[2,2]]
k_iter = 4
nodes_arr = np.array(nodes)
center_arr = np.array(center)

def update_center(id_arr):
    for i in range(len(center)):
        idx = np.where(id_arr == i)
        tmp_nodes = nodes_arr[idx]
        if len(tmp_nodes) == 0:
            continue
        center_arr[i] = np.mean(tmp_nodes, axis=0)


for i in range(k_iter):
    nodes_center_dist_x = (nodes_arr[:,0][:,np.newaxis] - center_arr[:,0])
    nodes_center_dist_y = (nodes_arr[:,1][:,np.newaxis] - center_arr[:,1])
    nodes_center_dist = np.sqrt(nodes_center_dist_x**2 + nodes_center_dist_y**2)
    min_dist_id = np.argmin(nodes_center_dist, axis=1)
    update_center(min_dist_id)

for i in range(len(center_arr)):
    print(f'center {i}: {center_arr[i]}')
    idx = np.where(min_dist_id == i)
    tmp_nodes = nodes_arr[idx]
    if len(tmp_nodes) == 0:
        continue
    inside_dist = np.linalg.norm(tmp_nodes - center_arr[i], axis=1)
    for sort_idx in np.argsort(inside_dist):
        print(tmp_nodes[sort_idx])