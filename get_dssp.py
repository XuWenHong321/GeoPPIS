import os, pickle
import numpy as np
from Bio import pairwise2
import subprocess

software_path = "./Software/"

"""
做了一点修改，用于训练预训练模型试试
"""


def process_dssp(dssp_file):
    absolute_input = os.path.abspath(dssp_file)
    # print("输入文件绝对路径:", absolute_input)
    aa_type = "ACDEFGHIKLMNPQRSTVWY"
    SS_type = "HBEGITSC"
    rASA_std = [115, 135, 150, 190, 210, 75, 195, 175, 200, 170,
                185, 160, 145, 180, 225, 115, 140, 155, 255, 230]

    with open(dssp_file, "r") as f:
        lines = f.readlines()

    seq = ""
    dssp_feature = []

    p = 0
    while lines[p].strip()[0] != "#":
        p += 1
    for i in range(p + 1, len(lines)):
        aa = lines[i][13]
        if aa == "!" or aa == "*":
            continue
        seq += aa
        SS = lines[i][16]
        if SS == " ":
            SS = "C"
        SS_vec = np.zeros(9) # The last dim represents "Unknown" for missing residues
        SS_vec[SS_type.find(SS)] = 1
        PHI = float(lines[i][103:109].strip())
        PSI = float(lines[i][109:115].strip())
        ACC = float(lines[i][34:38].strip())
        ASA = min(100, round(ACC / rASA_std[aa_type.find(aa)] * 100)) / 100
        dssp_feature.append(np.concatenate((np.array([PHI, PSI, ASA]), SS_vec)))

    return seq, dssp_feature


def match_dssp(seq, dssp, ref_seq):
    alignments = pairwise2.align.globalxx(ref_seq, seq)
    ref_seq = alignments[0].seqA
    seq = alignments[0].seqB

    SS_vec = np.zeros(9) # The last dim represent "Unknown" for missing residues
    SS_vec[-1] = 1
    padded_item = np.concatenate((np.array([360, 360, 0]), SS_vec))

    new_dssp = []
    for aa in seq:
        if aa == "-":
            new_dssp.append(padded_item)
        else:
            new_dssp.append(dssp.pop(0))

    matched_dssp = []
    for i in range(len(ref_seq)):
        if ref_seq[i] == "-":
            continue
        matched_dssp.append(new_dssp[i])

    return matched_dssp


def transform_dssp(dssp_feature):
    dssp_feature = np.array(dssp_feature)
    angle = dssp_feature[:,0:2]
    ASA_SS = dssp_feature[:,2:]

    radian = angle * (np.pi / 180)

    dssp_feature = np.concatenate([np.sin(radian), np.cos(radian), ASA_SS[:, :]], axis = 1)

    return dssp_feature


def get_dssp(ID, ref_seq):
    os.system("D:/anaconda3\envs\sp/Library/bin/mkdssp -i ./datasets/qingdaoyiyuan_case/pro_pdb_AB/{}.pdb -o ./datasets/qingdaoyiyuan_case/dssp/{}.dssp".format( ID, ID))
    dssp_seq, dssp_matrix = process_dssp("./datasets/qingdaoyiyuan_case/dssp/" + ID + ".dssp")
    if dssp_seq != ref_seq:
        print(dssp_seq)
        print(ref_seq)
        dssp_matrix = match_dssp(dssp_seq, dssp_matrix, ref_seq)

    np.save("./datasets/qingdaoyiyuan_case/dssp/" + ID, transform_dssp(dssp_matrix))
    script_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(script_path, "datasets", "qingdaoyiyuan_case", "dssp", ID + ".dssp")
    subprocess.run(["cmd", "/c", "del", file_path], check=True)




metal_train_native = {}
seqs = {}
with open("./datasets/qingdaoyiyuan_case/case.fa", "r") as f:
    lines = f.readlines()
    length = len(lines)
    N = int(length / 2)  # 每个蛋白质由3行表示
    for i in range(N):
        line = str(lines[2 * i]).rstrip('\n')  # 移除换行符
        # print(line)
        idx = line[1:]  # 从第2个字符开始到最后，提取ID
        # print(idx)
        sequence = str(lines[2 * i + 1]).rstrip('\n')  # 提取序列
        seqs[idx] = sequence
        # label_str = str(lines[2 * i + 2]).rstrip('\n')  # 提取标签字符串
        # label = [int(bit) for bit in label_str]  # 将字符串转换为整数列表
        # metal_train_native[idx] = (sequence, label)

bad_list = ['3RJQ_A_r']
for ID in seqs:
    print(ID)
    get_dssp(ID, seqs[ID])
