import argparse
from sklearn.model_selection import KFold

parser = argparse.ArgumentParser()
parser.add_argument('--models-dir', metavar='PATH', default='./models/',
                    help='directory to save trained models, default=./models/')
parser.add_argument('--num-workers', metavar='N', type=int, default=4, # 4
                   help='number of threads for loading data, default=4')
parser.add_argument('--max-nodes', metavar='N', type=int, default=3000, # 3000
                    help='max number of nodes per batch, default=3000')
parser.add_argument('--epochs', metavar='N', type=int, default=50,
                    help='training epochs, default=100')
parser.add_argument('--cath-data', metavar='PATH', default='./data/chain_set.jsonl',
                    help='location of CATH dataset, default=./data/chain_set.jsonl')
parser.add_argument('--cath-splits', metavar='PATH', default='./data/chain_set_splits.json',
                    help='location of CATH split file, default=./data/chain_set_splits.json')
parser.add_argument('--ts50', metavar='PATH', default='./data/ts50.json',
                    help='location of TS50 dataset, default=./data/ts50.json')
parser.add_argument('--train', action="store_true", help="train a model")
parser.add_argument('--test-r', metavar='PATH', default=None,
                    help='evaluate a trained model on recovery (without training)')
parser.add_argument('--test-p', metavar='PATH', default=None,
                    help='evaluate a trained model on perplexity (without training)')
parser.add_argument('--n-samples', metavar='N', default=100,
                    help='number of sequences to sample (if testing recovery), default=100')

args = parser.parse_args()
assert sum(map(bool, [args.train, args.test_p, args.test_r])) == 1, \
    "Specify exactly one of --train, --test_r, --test_p"

import torch
import torch.nn as nn
import gvp.data as da
from datetime import datetime
import tqdm, os, json
import numpy as np

import torch_geometric
from functools import partial

from gvp.models import  GVPModel_GRU
from sklearn.metrics import auc, precision_recall_curve

from sklearn.metrics import  roc_auc_score, confusion_matrix

from noam_opt import *

import warnings

# 忽略所有 RuntimeWarning
warnings.filterwarnings("ignore", category=RuntimeWarning)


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

                if len(data['coords']) != len(data['sequence']) or len(data['rsa']) != len(data['sequence']):
                    continue
                if path == train_path:
                    train_dataset.append(data)
                elif path == test_path:
                    test_dataset.append(data)
    return train_dataset, test_dataset

print = partial(print, flush=True)

node_dim = (128, 16)
edge_dim = (32, 1)
train_path = "datasets/pro_model/pro_protein.jsonl"
test_path = "datasets/test_dateset.jsonl"
out_path = "datasets/pro_model/model/"

device = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(args.models_dir): os.makedirs(args.models_dir)
model_id = int(datetime.timestamp(datetime.now()))
dataloader = lambda x: torch_geometric.data.DataLoader(x, 
                        num_workers=args.num_workers,
                        batch_sampler=da.BatchSampler(
                            x.node_counts, max_nodes=args.max_nodes))

def main():

    print("Loading dataset")

    train_dataset, test_dataset = PPIDataset(train_path, test_path)
    testset = da.ProteinGraphDataset_PPI_pro(test_dataset)


    seed = 42
    folds = 6
    b_paths = []
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train_index, val_index) in enumerate(kf.split(train_dataset)):
        print(f"\n========== Fold {fold + 1} ==========")
        #pssm 改
        model = GVPModel_GRU(node_in_dim=(1038, 3), node_h_dim=node_dim,
                             edge_in_dim=(32, 1), edge_h_dim=edge_dim,
                             seq_in=False, num_layers=3, drop_rate=0.3).to(device)
        # 创建训练集和验证集
        trainset = da.ProteinGraphDataset_PPI_pro([train_dataset[i] for i in train_index])

        valset = da.ProteinGraphDataset_PPI_pro([train_dataset[i] for i in val_index])

        b_path = train(model, trainset, valset, testset, fold, 1)
        print(b_path)

    
    
def train(model, trainset, valset, testset, fold, pro_train_flag):
    train_loader, val_loader, test_loader = map(dataloader,
                    (trainset, valset, testset))

    #确定alpha beta值，如果是预训练，alpha=0 beta = 1， 正式训练alpha = 0.2， beta = 0.8
    if pro_train_flag == 1:
        a, b = 0, 1
        epochs = 20


    optimizer = get_std_opt('PRO', model.parameters(), 30000)
    best_path, best_val = None, 0
    best_loss = np.inf
    down_count = 0
    lookup = train_loader.dataset.num_to_letter
    for epoch in range(epochs):
        model.train()
        loss = loop(model, train_loader, a, b, optimizer=optimizer)  # , acc, confusion
        path = f"{out_path}/{model_id}_{fold}_{pro_train_flag}_{epoch}.pt"
        torch.save(model.state_dict(), path)
        print(f'EPOCH {epoch} TRAIN loss: {loss:.4f} ')
        
        model.eval()
        with torch.no_grad():
            loss = loop(model, val_loader, a, b)

        print(f'EPOCH {epoch} VAL loss: {loss:.4f} ')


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

        
    print(f"TESTING: loading from {best_path}")
    model.load_state_dict(torch.load(best_path))

    model.eval()
    with torch.no_grad():
        loss = loop(model, test_loader, a, b)

    print(f'TEST loss: {loss:.4f} ')
    return best_path



#  到这啦，处理alpha和beta
def loop(model, dataloader, a, b, optimizer=None):

    t = tqdm.tqdm(dataloader)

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

        rsa_labels = batch.rsa_labels[batch.mask]
        rsa_pred = rsa_pred.squeeze(-1)
        rsa_labels = rsa_labels.squeeze(-1)

        rsa_loss = loss_rsa(rsa_pred, rsa_labels)

        loss_value = b * rsa_loss
        # 问题出在这里
        if optimizer:
            loss_value.backward()
            optimizer.step()

        logits = binding_logits.sigmoid()
        train_preds.append(logits.detach().cpu().numpy())

        num_nodes = int(batch.mask.sum())
        total_loss += float(loss_value) * num_nodes
        total_count += num_nodes

        t.set_description('loss: %.4f' % (loss_value.item()))
        torch.cuda.empty_cache()

    return total_loss / total_count #, train_metric#, train_preds, train_Y



    
if __name__== "__main__":
    main()