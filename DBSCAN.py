import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


def dbscan(points_3d, probabilities, epsilon, rho_min, threshold, rsa_valus, rsa_threshold=0.1):
    """
    更新预测概率：边界点的预测概率保持不变，非边界点的预测概率替换为局部密度。

    参数:
        points_3d (np.array): 点的三维坐标，形状为 (n_samples, 3)。
        probabilities (np.array): 每个点的预测概率，形状为 (n_samples,)。
        epsilon (float): DBSCAN 的邻域半径。
        rho_min (float): 局部密度的阈值。
        threshold (float): 预测概率的阈值。

    返回:
        updated_probabilities (np.array): 更新后的预测概率。
        boundary_sites_coords (np.array): 边界点的坐标。
        boundary_sites_probs (np.array): 边界点的原始预测概率。
    """

    # 将点的三维坐标和概率合并为一个特征数组
    features = np.hstack((points_3d, probabilities.reshape(-1, 1)))

    # 检查是否存在无穷大值或NaN值
    if np.isinf(features).any():
        # print("Features contain infinity or NaN values.")
        # features = np.nan_to_num(features, nan=np.nanmean(features))  # 替换NaN值
        features = np.where(np.isinf(features), 10000, features)

    # 标准化特征
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 创建 DBSCAN 对象并拟合数据
    dbscan = DBSCAN(eps=epsilon, min_samples=2)
    clusters = dbscan.fit_predict(features_scaled)

    # 使用 NearestNeighbors 获取每个点的邻居
    nbrs = NearestNeighbors(radius=epsilon).fit(features_scaled)
    distances, indices = nbrs.radius_neighbors(features_scaled)

    # 计算每个点的局部密度
    local_density = np.zeros(len(features_scaled))
    for i in range(len(features_scaled)):
        local_density[i] = np.mean(probabilities[indices[i]])

    # 确定边界点
    boundary_sites = [
        i
        for i in range(len(features_scaled))
        if local_density[i] >= rho_min and probabilities[i] > threshold
    ]

    # 确定欺骗点
    fake_sites = [
        i
        for i in range(len(features_scaled))
        if local_density[i] < rho_min and probabilities[i] > threshold
    ]
    # print("总的：", len(features_scaled))
    # print("边界点：", len(boundary_sites))
    # print("欺骗点：", len(fake_sites))

    # 获取边界点的坐标和概率
    boundary_sites_coords = points_3d[boundary_sites]
    boundary_sites_probs = probabilities[boundary_sites]

    # 更新预测概率：边界点保持不变，非边界点替换为局部密度
    updated_probabilities = np.copy(probabilities)
    boundary_sites_indices = set(boundary_sites)
    for i in range(len(features_scaled)):
        if i in fake_sites:
            updated_probabilities[i] = local_density[i]
        if i in boundary_sites_indices:
            updated_probabilities[i] = updated_probabilities[i] + 0.1

    return updated_probabilities


def estimate_epsilon(points_scaled, k=3):
    """
    基于 k-近邻距离估计 DBSCAN 的 epsilon 参数，通过检测距离分布的拐点。

    参数:
        points_scaled: 标准化后的坐标数组，形状 (n_samples, dim)
        k: 近邻数（默认 3）

    返回:
        epsilon: 推荐的 epsilon 值（邻域半径）
    """
    # 计算每个点的 k-近邻距离
    nbrs = NearestNeighbors(n_neighbors=k).fit(points_scaled)
    distances, _ = nbrs.kneighbors(points_scaled)

    # 提取第 k 近邻距离并排序
    sorted_distances = np.sort(distances[:, k - 1])

    # 如果数据点太少，返回默认值
    if len(sorted_distances) < 3:
        return 1.0

    # 计算二阶差分，找到曲率最大点（拐点）
    diff2 = np.diff(sorted_distances, 2)  # 二阶差分
    if len(diff2) == 0:
        return sorted_distances[-1] if len(sorted_distances) > 0 else 1.0

    # 找到二阶差分最大的索引（拐点）
    elbow_index = np.argmax(diff2) + 1  # +1 因 diff2 比 sorted_distances 短
    epsilon = sorted_distances[elbow_index]

    # 确保 epsilon 合理（避免过小或过大）
    epsilon = max(0.1, min(epsilon, sorted_distances[-1]))

    return epsilon


def dbscan_surface(points_3d, probabilities, rsa_values, epsilon, rho_min, threshold, rsa_threshold=0.1):
    """
    更新预测概率：只对表面点（基于 RSA 筛选）进行 DBSCAN 聚类和概率更新。
    边界点的预测概率保持不变，非边界点的预测概率替换为局部密度，非表面点保持原始概率。

    参数:
        points_3d (np.array): 点的三维坐标，形状为 (n_samples, 3)。
        probabilities (np.array): 每个点的预测概率，形状为 (n_samples,)。
        rsa_values (np.array): 每个点的 RSA 值，形状为 (n_samples,)。
        epsilon (float): DBSCAN 的邻域半径。
        rho_min (float): 局部密度的阈值。
        threshold (float): 预测概率的阈值。
        rsa_threshold (float): RSA 的阈值，用于筛选表面点，默认值为 0.1。

    返回:
        updated_probabilities (np.array): 更新后的预测概率。
        boundary_sites_coords (np.array): 边界点的坐标。
        boundary_sites_probs (np.array): 边界点的原始预测概率。
    """

    # 检查输入数组长度是否一致
    assert len(points_3d) == len(probabilities) == len(rsa_values), "Input arrays must have the same length."

    # 筛选表面点：RSA 值大于阈值的点视为表面点
    surface_mask = rsa_values > rsa_threshold
    surface_indices = np.where(surface_mask)[0]  # 表面点的索引
    non_surface_indices = np.where(~surface_mask)[0]  # 非表面点的索引

    # 如果没有表面点，直接返回原始概率
    if len(surface_indices) == 0:
        return np.copy(probabilities), np.array([]), np.array([])

    # 提取表面点的坐标、概率和 RSA 值
    surface_points = points_3d[surface_indices]
    surface_probs = probabilities[surface_indices]

    # 将表面点的三维坐标和概率合并为一个特征数组
    features = np.hstack((surface_points, surface_probs.reshape(-1, 1)))

    # 检查是否存在无穷大值或 NaN 值
    if np.isinf(features).any():
        features = np.where(np.isinf(features), 10000, features)

    # 标准化特征
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 创建 DBSCAN 对象并拟合表面点数据
    dbscan = DBSCAN(eps=epsilon, min_samples=2)
    clusters = dbscan.fit_predict(features_scaled)

    # 使用 NearestNeighbors 获取每个表面点的邻居
    nbrs = NearestNeighbors(radius=epsilon).fit(features_scaled)
    distances, indices = nbrs.radius_neighbors(features_scaled)

    # 计算每个表面点的局部密度
    local_density = np.zeros(len(features_scaled))
    for i in range(len(features_scaled)):
        local_density[i] = np.mean(surface_probs[indices[i]])

    # 确定边界点（只在表面点中）
    boundary_sites = [
        i for i in range(len(features_scaled))
        if local_density[i] >= rho_min and surface_probs[i] > threshold
    ]

    # 确定欺骗点（只在表面点中）
    fake_sites = [
        i for i in range(len(features_scaled))
        if local_density[i] < rho_min and surface_probs[i] > threshold
    ]

    # 获取边界点的坐标和概率（映射回原始索引）
    boundary_sites_coords = surface_points[boundary_sites]
    boundary_sites_probs = surface_probs[boundary_sites]

    # 初始化更新后的概率数组，保持原始值
    updated_probabilities = np.copy(probabilities)

    # 只更新表面点的概率
    surface_boundary_indices = surface_indices[boundary_sites]  # 边界点的全局索引
    surface_fake_indices = surface_indices[fake_sites]          # 欺骗点的全局索引

    # 更新欺骗点的概率为局部密度
    for i in surface_fake_indices:
        local_idx = np.where(surface_indices == i)[0][0]  # 映射到表面点中的局部索引
        updated_probabilities[i] = local_density[local_idx]

    # 更新边界点的概率（增加 0.1）
    for i in surface_boundary_indices:
        updated_probabilities[i] += 0.1

    return updated_probabilities


# # 示例用法
# points_3d = np.array([[1, 2, 3], [2, 2, 3], [2, 3, 4], [8, 7, 9], [8, 8, 9], [25, 80, 15]])
# probabilities = np.array([0.9, 0.85, 0.8, 0.7, 0.65, 0.95])
# epsilon = 0.7
# rho_min = 0.5
# threshold = 0.7
#
# updated_probabilities = update_probabilities_with_local_density(
#     points_3d, probabilities, epsilon, rho_min, threshold
# )
#
# print("预测概率", updated_probabilities)
# print("边界点\n", boundary_sites_coords)
# print("Boundary sites probabilities:", boundary_sites_probs)

# # 打印结果
# print("Boundary sites indices:", boundary_sites)
# print("Updated probabilities:", updated_probabilities)

