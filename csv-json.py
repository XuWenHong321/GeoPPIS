import csv
import json
import torch
import numpy as np
import freesasa
import math


# CSV 文件路径
csv_file_path = 'datasets/PRO_test315.csv'
# JSON 文件路径
json_file_path = 'datasets/test_315.jsonl'
root = 'feature/input_ProtTrans_dssp/'
Dataset_Path = 'datasets/'


def RSA_dict(data):

    c = data[4]
    print(c)

    structure = freesasa.Structure(Dataset_Path + "pdb_test315/" + data + ".pdb")
    result = freesasa.calc(structure, freesasa.Parameters(
        {'algorithm': freesasa.LeeRichards, 'n-slices': 100, 'probe-radius': 1.4}))
    residueAreas = result.residueAreas()
    RSA = []

    for r in residueAreas[c].keys():
        RSA_AA = []
        RSA_AA.append(min(1, residueAreas[c][r].relativeTotal)) # 只用到了总的相对溶剂可及性
        if math.isnan(residueAreas[c][r].relativeSideChain):
            RSA_AA.append(0)
        else:
            RSA_AA.append(min(1, residueAreas[c][r].relativeSideChain))
        RSA.append(RSA_AA)
    return RSA


def get_pdb_xyz(pdb_file, a):
    current_pos = -1000
    X = []
    current_aa = {} # 'N', 'CA', 'C', 'O'
    for line in pdb_file:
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
                current_pos = line[22:27].strip()

        if line[0:4].strip() == "ATOM":
            atom = line[13:16].strip()
            if atom in ['N', 'CA', 'C', 'O']:
                xyz = np.array([line[30:38].strip(), line[38:46].strip(), line[46:54].strip()]).astype(np.float32)
                current_aa[atom] = xyz
    return np.array(X)


def get_pdb_xyz_new(ID, pdb_file, a, seq_length=None):
    current_pos = -1000
    X = []
    current_aa = {}  # 'N', 'CA', 'C', 'O'

    for line in pdb_file:
        if line[0:4].strip() == "ATOM" and line[22:27].strip() != current_pos or line[0:4].strip() == "TER":
            if current_aa != {}:
                if a in current_aa:
                    X.append(current_aa[a])
                else:
                    X.append([float('nan'), float('nan'), float('nan')])
                current_aa = {}
            if line[0:4].strip() != "TER":
                current_pos = line[22:27].strip()

        if line[0:4].strip() == "ATOM":
            atom = line[13:16].strip()
            if atom in ['N', 'CA', 'C', 'O']:
                xyz = np.array([line[30:38].strip(), line[38:46].strip(), line[46:54].strip()]).astype(np.float32)
                current_aa[atom] = xyz

    # 处理最后一个残基
    if current_aa != {}:
        if a in current_aa:
            X.append(current_aa[a])
        else:
            X.append([float('nan'), float('nan'), float('nan')])

    # 如果提供了序列长度，确保 X 的长度与序列长度一致
    if seq_length != len(X):
        print("不相等！！！", ID)
        if len(X) < seq_length:
            while len(X) < seq_length:
                X.append([float('nan'), float('nan'), float('nan')])
        elif len(X) > seq_length:
            # 如果 X 比 seq_length 长，截断
            X = X[:seq_length]

    return np.array(X)



# 读取 CSV 文件并转换为字典列表
data = []
with open(csv_file_path, mode='r', encoding='utf-8') as csv_file:
    csv_reader = csv.DictReader(csv_file)
    for row in csv_reader: #  每一行，也就是每一个蛋白质
        print(row['ID'])
        X_dic = {}
        # 将标签列的字符串转换为列表
        row['label'] = json.loads(row['label'])
        # print(row['label'])
        for atom in ['N', 'CA', 'C', 'O']:
            with open(Dataset_Path + "pdb_test315/" + row['ID'] + ".pdb", "r") as f:
                X = get_pdb_xyz_new(row['ID'], f.readlines(), atom, len(row['sequence']))  # [L, 3]
                X_dic[atom] = X.tolist()

        row['coords'] = X_dic
        RSA = RSA_dict(row['ID'])
        RSA_l = []
        for i in RSA:
            RSA_l.append(i[0])
        row['pos'] = np.where(np.array(RSA_l) >= 0.05)[0].tolist()


        if len(RSA_l) != len(row['label']):
            print("不相等！！！", row["ID"])
            if len(RSA_l) < len(row['label']):
                while len(RSA_l) < len(row['label']):
                    RSA_l.append(0)
            elif len(RSA_l) > len(row['label']):
                # 如果 X 比 seq_length 长，截断
                RSA_l = RSA_l[:len(row['label'])]
        row['rsa'] = RSA_l

        data.append(row)



# 将字典列表写入 JSON 文件
with open(json_file_path, mode='w', encoding='utf-8') as json_file:
    json.dump(data, json_file, indent=4)