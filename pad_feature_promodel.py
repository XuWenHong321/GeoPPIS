import pickle
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

Dataset_Path = './datasets/'
Feature_Path = './datasets/'

NODE_DIM = 1024 + 14
max_len = 869 # within train & tests


def get_pdb_xyz(pdb_file):
    current_pos = -1000
    X = []
    current_aa = {} # 'N', 'CA', 'C', 'O'
    for line in pdb_file:
        if (line[0:4].strip() == "ATOM" and line[22:27].strip()) != current_pos or line[0:4].strip() == "TER":
            if current_aa != {}:
                X.append(current_aa["CA"]) # X.append([current_aa["N"], current_aa["CA"], current_aa["C"], current_aa["O"]])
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


def prepare_features(pdb_id, dataset):

    protrans = np.load(Feature_Path + f'ProtTrans/{pdb_id}.npy')  # 162, 1024正确
    print("protrans.s:", protrans.shape)
    dssp = np.load(Feature_Path + f'dssp/{pdb_id}.npy') ## 226,14错误
    print("dssp.s:", dssp.shape)
    node_features = np.hstack([protrans, dssp])


    # 将NumPy数组转换为Tensor
    node_features_tensor = torch.from_numpy(node_features)
    print(node_features_tensor.shape)




    # 保存Tensor到文件 改
    torch.save(node_features_tensor, Feature_Path + f'input_ProtTrans_dssp/{pdb_id}_node_feature.tensor')


def pickle2csv(metal_name):
    with open(Dataset_Path + metal_name + "_train.pkl", "rb") as f:
        train = pickle.load(f)

    train_IDs, train_sequences, train_labels = [], [], []
    for ID in train:
        train_IDs.append(ID)
        item = train[ID]
        train_sequences.append(item[0])
        train_labels.append(item[1])

    train_dic = {"ID": train_IDs, "sequence": train_sequences, "label": train_labels}
    train_dataframe = pd.DataFrame(train_dic)
    train_dataframe.to_csv(Dataset_Path + metal_name + '_train.csv', index=False)

    with open(Dataset_Path + metal_name + "_test.pkl", "rb") as f:
        test = pickle.load(f)

    test_IDs, test_sequences, test_labels = [], [], []
    for ID in test:
        test_IDs.append(ID)
        item = test[ID]
        test_sequences.append(item[0])
        test_labels.append(item[1])

    test_dic = {"ID": test_IDs, "sequence": test_sequences, "label": test_labels}
    test_dataframe = pd.DataFrame(test_dic)
    test_dataframe.to_csv(Dataset_Path + metal_name + '_test.csv', index=False)



if __name__ == '__main__':


    metal_train_native = {}
    seqs = {}

    # 打开文件并读取内容
    # with open("./datasets/pro_model/pro_protein.fa", "r") as f:
    with open("./datasets/qingdaoyiyuan_case/case.fa", "r") as f:
        lines = f.readlines()
        length = len(lines)
        # N = int(length / 3)  # 每个蛋白质由3行表示
        N = int(length / 2)  # 每个蛋白质由3行表示
        for i in range(N):
            # line = str(lines[3 * i]).rstrip('\n')  # 移除换行符
            line = str(lines[2 * i]).rstrip('\n')  # 移除换行符
            # print(line)
            idx = line[1:]  # 从第2个字符开始到最后，提取ID
            # print(idx)
            # sequence = str(lines[3 * i + 1])  # 提取序列
            sequence = str(lines[2 * i + 1])  # 提取序列
            # label_str = str(lines[3 * i + 2]).rstrip('\n')  # 提取标签字符串
            # label = [int(bit) for bit in label_str]  # 将字符串转换为整数列表
            # metal_train_native[idx] = (sequence, label)
            seqs[idx] = sequence

    # 遍历字典并打印序列和标签
    for ID, seq in seqs.items():
        print(f"ID: {ID}")
        prepare_features(ID, seq)  # 传递序列和标签给prepare_features函数


