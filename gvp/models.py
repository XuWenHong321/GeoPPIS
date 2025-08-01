import numpy as np
import torch
import torch.nn as nn
from . import GVP, GVPConvLayer, LayerNorm, tuple_index
import torch.nn.functional as F


#  最终版本模型
class GVPModel_GRU(nn.Module):
    def __init__(self, node_in_dim, node_h_dim,
                 edge_in_dim, edge_h_dim,
                 seq_in=False, num_layers=5, drop_rate=0.1, gru_hidden_dim=256, gru_num_layers=1):
        super(GVPModel_GRU, self).__init__()

        if seq_in:
            self.W_s = nn.Embedding(20, 20)  # 氨基酸嵌入
            node_in_dim = (node_in_dim[0] + 20, node_in_dim[1])

        # 添加GRU模块
        self.bi_gru = nn.GRU(input_size=node_in_dim[0],  # 输入维度（包括嵌入后的序列特征）
                          hidden_size=gru_hidden_dim // 2,  # GRU隐藏层维度
                          num_layers=gru_num_layers,  # GRU层数
                          batch_first=True,  # 输入和输出的维度为 [batch, seq_len, feature]
                          bidirectional=True)  # 双向GRU

        # 调整 GVP 输入维度：GRU 输出维度替换标量特征维度
        adjusted_node_in_dim = (gru_hidden_dim, node_in_dim[1])  # (gru_hidden_dim, n_vector)


        self.W_v = nn.Sequential(
            LayerNorm(adjusted_node_in_dim),
            GVP(adjusted_node_in_dim, node_h_dim, activations=(F.relu, torch.sigmoid))
        )
        self.W_e = nn.Sequential(
            LayerNorm(edge_in_dim),
            GVP(edge_in_dim, edge_h_dim, activations=(F.relu, torch.sigmoid))
        )

        self.layers = nn.ModuleList(
            GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate)
            for _ in range(num_layers))

        ns, _ = node_h_dim
        self.W_out = nn.Sequential(
            LayerNorm(node_h_dim),
            GVP(node_h_dim, (ns, 0))
        )

        # RSA预测分支
        self.rsa_head = nn.Sequential(
            nn.Linear(ns, 2 * ns), nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Linear(2 * ns, 1)  # 输出1维，用于回归（RSA值）
        )

        self.dense = nn.Sequential(
            nn.Linear(ns, 2 * ns), nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Linear(2 * ns, 1)
        )

    def forward(self, h_V, edge_index, h_E, seq=None, batch=None):
        '''
        :param h_V: tuple (s, V) of node embeddings
        :param edge_index: `torch.Tensor` of shape [2, num_edges]
        :param h_E: tuple (s, V) of edge embeddings
        :param seq: if not `None`, int `torch.Tensor` of shape [num_nodes]
                    to be embedded and appended to `h_V`
        '''
        if seq is not None:
            seq = self.W_s(seq)  # 嵌入序列
            h_V = (torch.cat([h_V[0], seq], dim=-1), h_V[1])

        # 提取节点标量特征和向量特征
        scalar_features, vector_features = h_V  # scalar_features: [num_nodes, n_scalar], vector_features: [num_nodes, n_vector, 3]

        # 将标量特征输入到 Bidirectional GRU
        scalar_features = scalar_features.unsqueeze(1)  # [num_nodes, 1, n_scalar]
        gru_out, _ = self.bi_gru(scalar_features)  # [num_nodes, 1, gru_hidden_dim]
        enhanced_scalar_features = gru_out.squeeze(1)  # [num_nodes, gru_hidden_dim]

        # 重新组合节点嵌入：GRU 处理后的标量特征 + 原始向量特征
        h_V = (enhanced_scalar_features, vector_features)  # [num_nodes, (gru_hidden_dim, n_vector)]

        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)

        for layer in self.layers:
            h_V = layer(h_V, edge_index, h_E)

        out = self.W_out(h_V)

        # 两个任务的输出
        binding_logits = self.dense(out)  # 结合位点预测
        rsa_pred = self.rsa_head(out)  # RSA预测

        return binding_logits, rsa_pred#, out, enhanced_scalar_features
