import csv
import json
import torch
import numpy as np
import freesasa
import math


"这个文件就是将含有蛋白质id和标签的csv文件转化成有id 标签 和各个原子坐标的json文件"
"我需要利用RSA_dict函数，利用pdb文件计算rsa，然后计算pos，然后写入json文件"
"我又加入了修改，把rsa数据放入data，进行多任务学习"

"这里是训练预训练模型的数据处理文件"
# CSV 文件路径
# csv_file_path = 'datasets/pro_model/pro_protein.csv'
csv_file_path = 'datasets/qingdaoyiyuan_case/case.csv'
# JSON 文件路径
# json_file_path = 'datasets/pro_model/pro_protein.jsonl'
json_file_path = 'datasets/qingdaoyiyuan_case/case.jsonl'
# root = 'feature/input_ProtTrans_dssp/'
# Dataset_Path = 'datasets/pro_model/'
Dataset_Path = 'datasets/qingdaoyiyuan_case/'


def RSA_dict(data):
    RSA_dict = {}
    protein = data[0:4]
    c = data[4]
    print(c)

    structure = freesasa.Structure(Dataset_Path + "pro_pdb_AB/" + data + ".pdb")
    result = freesasa.calc(structure, freesasa.Parameters(
        {'algorithm': freesasa.LeeRichards, 'n-slices': 100, 'probe-radius': 1.4}))
    residueAreas = result.residueAreas()
    RSA = []

    # if ci == '*':
    #     ci = ' '
    for r in residueAreas[c].keys():
        RSA_AA = []
        RSA_AA.append(min(1, residueAreas[c][r].relativeTotal))
        RSA_AA.append(min(1, residueAreas[c][r].relativePolar))
        RSA_AA.append(min(1, residueAreas[c][r].relativeApolar))
        RSA_AA.append(min(1, residueAreas[c][r].relativeMainChain))
        if math.isnan(residueAreas[c][r].relativeSideChain):
            RSA_AA.append(0)
        else:
            RSA_AA.append(min(1, residueAreas[c][r].relativeSideChain))
        RSA.append(RSA_AA)
    # print(RSA)
    return RSA
    # f = open('./Data/DBD/data/feature_data/RSA_dict.pkl', 'wb')
    # pickle.dump(RSA_dict, f)

def get_pdb_xyz(pdb_file, a):
    current_pos = -1000
    X = []
    current_aa = {} # 'N', 'CA', 'C', 'O'
    for line in pdb_file:
        # if (line[0:4].strip() == "ATOM" and int(line[22:26].strip()) != current_pos) or line[0:4].strip() == "TER":
        if (line[0:4].strip() == "ATOM" and line[22:27].strip()) != current_pos or line[0:4].strip() == "TER":
            if current_aa != {}:
                # 检查字典中是否存在键a
                if a in current_aa:
                    X.append(current_aa[a])
                else:
                    # 如果不存在键a，则添加[NaN, NaN, NaN]到X中
                    X.append([float('nan'), float('nan'), float('nan')])
                current_aa = {}
            if line[0:4].strip() != "TER":
                # current_pos = int(line[22:26].strip())
                current_pos = line[22:27].strip()

        if line[0:4].strip() == "ATOM":
            atom = line[13:16].strip()
            if atom in ['N', 'CA', 'C', 'O']:
                xyz = np.array([line[30:38].strip(), line[38:46].strip(), line[46:54].strip()]).astype(np.float32)
                current_aa[atom] = xyz
    return np.array(X)

# 读取 CSV 文件并转换为字典列表
data = []
with open(csv_file_path, mode='r', encoding='utf-8') as csv_file:
    csv_reader = csv.DictReader(csv_file)
    for row in csv_reader: #  每一行，也就是每一个蛋白质
        print(row['ID'])
        X_dic = {}
        # 将标签列的字符串转换为列表
        # row['label'] = json.loads(row['label']) # 这里把label去掉
        # print(row['label'])
        for atom in ['N', 'CA', 'C', 'O']:
            with open(Dataset_Path + "pro_pdb_AB/" + row['ID'] + ".pdb", "r") as f:
                X = get_pdb_xyz(f.readlines(), atom)  # [L, 3]
                X_dic[atom] = X.tolist()
        # X = torch.load(root + f"{row['ID']}_X.tensor")
        # padded_X = torch.tensor(X, dtype=torch.float)
        # node_feature = torch.load(root + f"{row['ID']}_node_feature.tensor")
        row['coords'] = X_dic
        print(len(row['coords']["CA"]))
        RSA = RSA_dict(row['ID'])
        RSA_l = []
        for i in RSA:
            RSA_l.append(i[0])
        row['pos'] = np.where(np.array(RSA_l) >= 0.05)[0].tolist()
        row['rsa'] = RSA_l
        # print("筛选前：", len(RSA))
        # print("筛选后：", row['pos'])
        # print("label长度：", len(row['label']))
        # print("rsa长度：", row['rsa'])
        # print("X", X_dic)
        data.append(row)

# for pdb_id in ID_list:
#     # 改 跳过drop
#     if pdb_id in drop:
#         continue
#     if task == "Metal":
#         all_protein_data[pdb_id] = torch.load(root + f"{pdb_id}_X.tensor"), torch.load(
#             root + f"{pdb_id}_node_feature.tensor"), torch.load(
#             root + f"{pdb_id}_mask.tensor")  ,torch.load(root+f"{pdb_id}_label_mask.tensor"),torch.load(root+f"{pdb_id}_label.tensor")
#     else:
#         all_protein_data[pdb_id] = torch.load(root + f"{pdb_id}_X.tensor"), torch.load(
#             root + f"{pdb_id}_node_feature.tensor"), torch.load(
#             root + f"{pdb_id}_mask.tensor"), torch.load(root+f"{pdb_id}_label.tensor")

# 将字典列表写入 JSON 文件
with open(json_file_path, mode='w', encoding='utf-8') as json_file:
    json.dump(data, json_file, indent=4)