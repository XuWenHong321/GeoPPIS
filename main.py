import argparse
import math
# from 脚本_可视化效果图 import plot_model_performance
from sklearn.model_selection import KFold
from DBSCAN import dbscan_surface
import csv


parser = argparse.ArgumentParser()
parser.add_argument('--models-dir', metavar='PATH', default='./models/',
                    help='directory to save trained models, default=./models/')
parser.add_argument('--num-workers', metavar='N', type=int, default=0, # 4
                   help='number of threads for loading data, default=4')
parser.add_argument('--max-nodes', metavar='N', type=int, default=3000,
                    help='max number of nodes per batch, default=3000')
parser.add_argument('--epochs', metavar='N', type=int, default=40,
                    help='training epochs, default=100')
parser.add_argument('--cath-data', metavar='PATH', default='./data/chain_set.jsonl',
                    help='location of CATH dataset, default=./data/chain_set.jsonl')
parser.add_argument('--cath-splits', metavar='PATH', default='./data/chain_set_splits.json',
                    help='location of CATH split file, default=./data/chain_set_splits.json')
parser.add_argument('--ts50', metavar='PATH', default='./data/ts50.json',
                    help='location of TS50 dataset, default=./data/ts50.json')
parser.add_argument('--test-r', metavar='PATH', default=None,
                    help='evaluate a trained model on recovery (without training)')
parser.add_argument('--test-p', metavar='PATH', default=None,
                    help='evaluate a trained model on perplexity (without training)')
parser.add_argument('--n-samples', metavar='N', default=100,
                    help='number of sequences to sample (if testing recovery), default=100')

args = parser.parse_args()


import torch
import torch.nn as nn
import gvp.data as da
from datetime import datetime
import tqdm, os, json
import numpy as np
from sklearn.metrics import confusion_matrix
import torch_geometric
from functools import partial
# from gvp.GVPmodel import GVPModel_GRU
from gvp.models import GVPModel_new, GVPModel_GRU
from sklearn.metrics import auc, roc_auc_score, precision_recall_curve

from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support

from noam_opt import *

import warnings


# 忽略所有 RuntimeWarning
warnings.filterwarnings("ignore", category=RuntimeWarning)


def Metric_new(preds, labels):  # 根据预测值和真实值计算和返回一些常用的分类模型性能指标
    labels = np.array(labels).reshape(-1)  # 将标签展平为一维数组
    preds = np.array(preds).reshape(-1)    # 将预测值展平为一维数组

    tn, fp, fn, tp = confusion_matrix(labels, preds > 0.5).ravel()

    mcc = ((tp * tn) - (fn * fp)) / ((tp + fn) * (tp + fp) * (tn + fp) * (tn + fn)) ** 0.5  # Matthews 相关系数

    AUC = roc_auc_score(labels, preds)  # ROC 曲线下面积
    precisions, recalls, _ = precision_recall_curve(labels, preds)  # 精确率-召回率曲线
    AUPRC = auc(recalls, precisions)  # PR 曲线下面积

    # 新增指标
    ACC = (tp + tn) / (tp + tn + fp + fn)  # 准确率 (Accuracy): 正确预测的样本比例
    Rec = tp / (tp + fn)  # 召回率 (Recall): 等同于 Sensitivity，已计算为 sn
    Pre = tp / (tp + fp)  # 精确率 (Precision): 等同于 pr，已计算
    F1 = 2 * (Pre * Rec) / (Pre + Rec)  # F1 分数: Precision 和 Recall 的调和平均数

    # 返回所有指标
    return AUC, AUPRC, mcc, ACC, Rec, Pre, F1


def Metric(preds, labels):  # 根据预测值和真实值计算和返回一些常用的分类模型性能指标
    labels = np.array(labels).reshape(-1)
    preds = np.array(preds).reshape(-1)

    tn, fp, fn, tp = confusion_matrix(labels, preds > 0.5).ravel()
    mcc = ((tp * tn) - (fn * fp)) / ((tp + fn) * (tp + fp) * (tn + fp) * (tn + fn)) ** 0.5

    AUC = roc_auc_score(labels, preds)
    precisions, recalls, _ = precision_recall_curve(labels, preds)  #######
    AUPRC = auc(recalls, precisions)
    return AUC, AUPRC, mcc

def PPIDataset(train_path, test_path):
    path_list = [train_path, test_path]
    train_dataset, val_dataset, test_dataset = [], [], []
    for path in path_list:
        with open(path) as f:
            dataset_splits = json.load(f)
            for data in dataset_splits:
                # print(data)
                ID = data['ID']
                coords = data['coords']
                data['coords'] = list(zip(
                    coords['N'], coords['CA'], coords['C'], coords['O']
                ))
                if path == train_path:
                    train_dataset.append(data)
                elif path == test_path:
                    test_dataset.append(data)
    return train_dataset, test_dataset

print = partial(print, flush=True)

node_dim = (128, 16)
edge_dim = (32, 1)
train_path = "datasets/train_dataset_new.jsonl"
test_path = "datasets/test_dateset_new.jsonl"
# test_path = "datasets/test_315.jsonl"
out_path = "out_new/"

device = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(args.models_dir): os.makedirs(args.models_dir)
model_id = int(datetime.timestamp(datetime.now()))
dataloader = lambda x: torch_geometric.data.DataLoader(x, 
                        num_workers=args.num_workers,
                        batch_sampler=da.BatchSampler(
                            x.node_counts, max_nodes=args.max_nodes))

def main():

    model = GVPModel_GRU(node_in_dim=(1038, 3), node_h_dim=node_dim,
                     edge_in_dim=(32, 1), edge_h_dim=edge_dim,
                     seq_in=False, num_layers=3, drop_rate=0.3).to(device)
    print("Loading dataset")
    train_dataset, test_dataset = PPIDataset(train_path, test_path)
    testset = da.ProteinGraphDataset_PPI2(test_dataset)
    test_loader = dataloader(testset)


    model_paths = ['out_new//1743573115_0_2_16.pt', 'out_new//1743573115_1_2_19.pt', 'out_new//1743573115_2_2_12.pt', 'out_new//1743573115_3_2_4.pt', 'out_new//1743573115_4_2_14.pt'] # second (33333) AUC:  0.8470 AUPRC:  0.5503 mcc:  0.4200 ACC:  0.8598 Rec:  0.4333 Pre:  0.5744 F1:  0.4940



    ######################################## test
    predictions = []
    for model_path in model_paths:
        model.load_state_dict(torch.load(model_path))
        model.eval()
        with torch.no_grad():
            loss, t_m, pred, Y = loop_dbscan(model, testset)
            print(f'TEST  AUC: {t_m[0]: .4f} AUPRC: {t_m[1]: .4f} mcc: {t_m[2]: .4f} ACC: {t_m[3]: .4f} Rec: {t_m[4]: .4f} Pre: {t_m[5]: .4f} F1: {t_m[6]: .4f} ')
            predictions.append(pred)
    final_pred = np.mean(predictions, axis=0)

    t_m = Metric_new(final_pred, Y)
    print(f'TEST  AUC: {t_m[0]: .4f} AUPRC: {t_m[1]: .4f} mcc: {t_m[2]: .4f} ACC: {t_m[3]: .4f} Rec: {t_m[4]: .4f} Pre: {t_m[5]: .4f} F1: {t_m[6]: .4f} ')
    ####################################

    seed = 42
    folds = 5
    b_first_paths = []
    b_second_paths = []
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train_index, val_index) in enumerate(kf.split(train_dataset)):


        print(f"\n========== Fold {fold + 1} ==========")

        #pssm 改
        model = GVPModel_GRU(node_in_dim=(1038, 3), node_h_dim=node_dim,
                             edge_in_dim=(32, 1), edge_h_dim=edge_dim,
                             seq_in=False, num_layers=3, drop_rate=0.2).to(device)
        # 创建训练集和验证集
        trainset = da.ProteinGraphDataset_PPI2([train_dataset[i] for i in train_index])
        valset = da.ProteinGraphDataset_PPI2([train_dataset[i] for i in val_index])


        pro_model_path = 'datasets/pro_model/model//1742536161_0_1_19.pt' # 这个（最终模型的预训练模型！！）
        pro_train_flag = 0
        for i in range(3):
            if pro_train_flag == 0:
                model.load_state_dict(torch.load(pro_model_path))
                first_train_path = train(model, trainset, valset, testset, fold, pro_train_flag)
                pro_train_flag = 1
                b_first_paths.append(first_train_path)
            elif pro_train_flag == 1:
                model.load_state_dict(torch.load(first_train_path))
                rsa_path = train(model, trainset, valset, testset, fold, pro_train_flag)
                pro_train_flag = 2
            else:
                model.load_state_dict(torch.load(rsa_path))
                b_second_path = train(model, trainset, valset, testset, fold, pro_train_flag)
                b_second_paths.append(b_second_path)
    print("first:", b_first_paths)
    print("second:", b_second_paths)


def train(model, trainset, valset, testset, fold, pro_train_flag):
    train_loader, val_loader, test_loader = map(dataloader,
                    (trainset, valset, testset))

    #确定alpha beta值，如果是预训练，alpha=0 beta = 1， 正式训练alpha = 0.2， beta = 0.8
    # 第一次训练位点，轮数40， 第二次训练rsa，轮数用20， 第三次训练位点，轮数30
    if pro_train_flag == 1:
        epochs = 20
        alpha, beta = 0, 1
    elif pro_train_flag == 0:
        alpha, beta = 0.2, 0.8
        epochs = 40
    else:
        alpha, beta = 0.2, 0.8
        epochs = 30

    optimizer = get_std_opt('PRO', model.parameters(), 30000)
    best_path, best_val_all, best_val = None, 0, None
    best_loss = np.inf
    down_count = 0
    lookup = train_loader.dataset.num_to_letter
    for epoch in range(epochs):
        model.train()
        loss, t_m = loop(model, train_loader, alpha, beta, optimizer=optimizer)  # , acc, confusion
        path = f"{out_path}/{model_id}_{fold}_{pro_train_flag}_{epoch}.pt"
        torch.save(model.state_dict(), path)
        print(f'EPOCH {epoch} TRAIN loss: {loss:.4f} AUC: {t_m[0]: .4f} AUPRC: {t_m[1]: .4f} mcc: {t_m[2]: .4f}')

        #  train
        # 保存 loss 和 AUC 到 CSV 文件
        metrics_train_path = f"{model_id}_{fold}_train_metrics.csv"
        # 如果文件不存在，创建并写入表头
        if not os.path.exists(metrics_train_path):
            with open(metrics_train_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Epoch', 'Train_Loss', 'Train_AUC', 'Train_AUPRC', 'Train_MCC'])

        # 追加当前 epoch 的 loss 和 AUC
        with open(metrics_train_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{loss:.4f}", f"{t_m[0]:.4f}", f"{t_m[1]:.4f}", f"{t_m[2]:.4f}"])

        # print_confusion(confusion, lookup=lookup)
        
        model.eval()
        with torch.no_grad():
            loss, t_m = loop(model, val_loader, alpha, beta)
        print(f'EPOCH {epoch} VAL loss: {loss:.4f} AUC: {t_m[0]: .4f} AUPRC: {t_m[1]: .4f} mcc: {t_m[2]: .4f}')

        #val
        # 保存 loss 和 AUC 到 CSV 文件
        metrics_val_path = f"{model_id}_{fold}_val_metrics.csv"
        # 如果文件不存在，创建并写入表头
        if not os.path.exists(metrics_val_path):
            with open(metrics_val_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Epoch', 'val_Loss', 'val_AUC', 'val_AUPRC', 'val_MCC'])

        # 追加当前 epoch 的 loss 和 AUC
        with open(metrics_val_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{loss:.4f}", f"{t_m[0]:.4f}", f"{t_m[1]:.4f}", f"{t_m[2]:.4f}"])

        # print_confusion(confusion, lookup=lookup)


        if pro_train_flag == 1:
            # loss
            if loss < best_loss:
                down_count = 0
                path_delete = best_path
                best_path, best_loss = path, loss
                if(path_delete != None):
                    os.remove(path_delete)  # 删除模型文件
            else:
                os.remove(path)  # 删除模型文件
                down_count = down_count + 1
                if down_count == 8:
                    break
            print(f'BEST {best_path} VAL loss: {best_loss:.4f}')
        else:
            if(math.isnan(t_m[2])):
                tool = 0
            else:
                tool = t_m[2]
            # AUC
            if t_m[0] + t_m[1] + tool > best_val_all:
                down_count = 0
                path_delete = best_path
                best_path, best_val_all = path, t_m[0] + t_m[1] + tool
                best_val = t_m
                if (path_delete != None):
                    os.remove(path_delete)  # 删除模型文件
            else:
                os.remove(path)  # 删除模型文件
                down_count = down_count + 1
                if down_count == 10: # 8
                    break
            print(f'BEST {best_path} VAL AUC: {best_val[0]: .4f} AUPRC: {best_val[1]: .4f} mcc: {best_val[2]: .4f}')

        
    print(f"TESTING: loading from {best_path}")
    model.load_state_dict(torch.load(best_path))

    model.eval()
    with torch.no_grad():
        loss, t_m = loop(model, test_loader, alpha, beta)
    # print(f'TEST loss: {loss:.4f} acc: {acc:.4f}')
    print(f'TEST loss: {loss:.4f} AUC: {t_m[0]: .4f} AUPRC: {t_m[1]: .4f} mcc: {t_m[2]: .4f}')
    return best_path
    # print_confusion(confusion,lookup=lookup)






#  到这啦，处理alpha和beta
def loop(model, dataloader, alpha=0.2, beta=0.8, optimizer=None):

    confusion = np.zeros((20, 20))
    t = tqdm.tqdm(dataloader)

    loss_binding = nn.BCEWithLogitsLoss(reduction='none')  # 定义二元交叉熵损失函数，reduction='none'表示不自动应用梯度的求和或平均。
    loss_rsa = nn.MSELoss()
    total_loss, total_correct, total_count = 0, 0, 0
    train_preds = []
    train_Y = []
    
    for batch in t:

        if optimizer: optimizer.zero_grad()
    
        batch = batch.to(device)
        h_V = (batch.node_s, batch.node_v)
        h_E = (batch.edge_s, batch.edge_v)
        
        binding_logits, rsa_pred = model(h_V, batch.edge_index, h_E)


        binding_logits = binding_logits[batch.mask]
        rsa_pred = rsa_pred[batch.mask]

        binding_labels = batch.labels[batch.mask]
        rsa_labels = batch.rsa_labels[batch.mask]

        binding_logits = binding_logits.squeeze(-1)
        rsa_pred = rsa_pred.squeeze(-1)

        binding_labels = binding_labels.squeeze(-1)
        rsa_labels = rsa_labels.squeeze(-1)

        binding_loss = loss_binding(binding_logits, binding_labels)
        rsa_loss = loss_rsa(rsa_pred, rsa_labels)
        loss = alpha * binding_loss + beta * rsa_loss

        loss_value = loss.sum() / batch.mask.sum()

        # 问题出在这里
        if optimizer:
            loss_value.backward()
            optimizer.step()

        logits = binding_logits.sigmoid()
        train_preds.append(logits.detach().cpu().numpy())
        train_Y.append(binding_labels.clone().detach().cpu().numpy())

        num_nodes = int(batch.mask.sum())
        total_loss += float(loss_value) * num_nodes
        total_count += num_nodes
        t.set_description('loss: %.4f' % (loss_value.item()))
        torch.cuda.empty_cache()

    train_preds = np.concatenate(train_preds)
    train_Y = np.concatenate(train_Y)
    train_metric = Metric(train_preds, train_Y)
    return total_loss / total_count, train_metric#, train_preds, train_Y

def loop_dbscan(model, dataloader, alpha=0.2, beta=0.8, optimizer=None):
    confusion = np.zeros((20, 20))
    t = tqdm.tqdm(dataloader)

    loss_binding = nn.BCEWithLogitsLoss(reduction='none')  # 定义二元交叉熵损失函数，reduction='none'表示不自动应用梯度的求和或平均。
    loss_rsa = nn.MSELoss()
    total_loss, total_correct, total_count = 0, 0, 0
    train_preds = []
    train_Y = []

    for batch in t:

        if optimizer: optimizer.zero_grad()

        batch = batch.to(device)
        h_V = (batch.node_s, batch.node_v)
        h_E = (batch.edge_s, batch.edge_v)

        binding_logits, rsa_pred = model(h_V, batch.edge_index, h_E)
        # print(batch)
        # logits, seq = logits[batch.mask], batch.seq[batch.mask]

        binding_logits = binding_logits[batch.mask]
        rsa_pred = rsa_pred[batch.mask]

        binding_labels = batch.labels[batch.mask]

        rsa_labels = batch.rsa_labels[batch.mask]

        binding_logits = binding_logits.squeeze(-1)
        rsa_pred = rsa_pred.squeeze(-1)

        binding_labels = binding_labels.squeeze(-1)
        rsa_labels = rsa_labels.squeeze(-1)

        binding_loss = loss_binding(binding_logits, binding_labels)
        rsa_loss = loss_rsa(rsa_pred, rsa_labels)

        loss = alpha * binding_loss + beta * rsa_loss
        loss_value = loss.sum() / batch.mask.sum()


        # 问题出在这里
        if optimizer:
            loss_value.backward()
            optimizer.step()

        logits = binding_logits.sigmoid()

        coords = batch.coords[:, 1, :][batch.mask].cpu().numpy()

        logits = dbscan_surface(coords, logits.detach().cpu().numpy(), rsa_labels.detach().cpu().numpy(), 2, 0.5, 0.3, 0.1) # 2.1
        train_preds.append(logits)
        train_Y.append(binding_labels.clone().detach().cpu().numpy())

        num_nodes = int(batch.mask.sum())
        total_loss += float(loss_value) * num_nodes
        total_count += num_nodes
        t.set_description('loss: %.4f' % (loss_value.item()))
        torch.cuda.empty_cache()

    train_preds = np.concatenate(train_preds)
    train_Y = np.concatenate(train_Y)
    train_metric = Metric_new(train_preds, train_Y)
    return total_loss / total_count, train_metric, train_preds, train_Y

    
if __name__== "__main__":
    main()