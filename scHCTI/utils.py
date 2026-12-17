import anndata as ad
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter
from tqdm import tqdm
import math
import scanpy as sc
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score,recall_score
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import precision_score
from sklearn.metrics.cluster import normalized_mutual_info_score
import concurrent.futures
import anndata as ad
from sklearn.metrics import confusion_matrix, roc_curve
def central(Graph):
    degree = Graph.getnnz(axis=1)
    centrality = 1 / degree
    centrality_max = np.max(centrality)
    centrality_min = np.min(centrality)
    centrality = 4 * (centrality - centrality_min) / (centrality_max - centrality_min)
    return centrality
def subgraph(graph, seed, n_neighbors, node_sele_prob):
    # cumprod是计算累积乘积
    total_matrix_size = 1 + np.cumprod(n_neighbors).sum()  # Number of nodes in the subgraph
    picked_nodes = {seed}  # One node in the batch
    last_layer_nodes = {seed}

    # Number of nodes selected in each layer. Initially, only the seed node is selected.
    to_pick = 1
    for n_neighbors_current in n_neighbors:  # Current layer neighbors
        to_pick = to_pick * n_neighbors_current
        # 寻找节点的邻居，所谓的节点的邻居就是矩阵中不为0的点,此时找的节点邻居是细胞混合基因之间关系。
        neighbors = graph[list(last_layer_nodes), :].nonzero()[1]  # Find neighbors of last_layer_nodes

        neighbors_prob = node_sele_prob[list(neighbors)]
        neighbors = list(set(neighbors))  # Make all nodes from the last layer part of the neighbors set
        # to_pick是设置的邻居节点数，len(neighbors)是实际的邻居节点数，取两者的最小值
        n_neigbors_real = min(
            to_pick,
            len(neighbors))  # Handle the case where the required number of neighbors is less than the actual number of neighbors
        if len(neighbors_prob) == 0:
            continue
        last_layer_nodes = set(
            np.random.choice(neighbors, n_neigbors_real, replace=False,
                             p=softmax(neighbors_prob)))  # Select non-repeated nodes from neighbors
        picked_nodes |= last_layer_nodes  # Update picked_nodes as last_layer_nodes ∪ picked_nodes
    indices = list(sorted(picked_nodes - {seed}))
    return indices

# neighbor=[20]是每个细胞的邻居数量
def singel(i,n_batch,RNA_matrix,node_ids,neighbor,ATAC_matrix,cell_size,dic):
    indices_ss = []
    RNA_matrix1 = RNA_matrix
    gene_indices_all = []
    peak_indices_all = []
    if i < n_batch:
        for index, node in enumerate(node_ids[i * cell_size:(i + 1) * cell_size]):
            rna_ = RNA_matrix1[:, node].todense()
            rna_[rna_ < 5] = 0
            degree_Rna = central(RNA_matrix1)
            degree_ATAC = central(ATAC_matrix)
            # transpose是转置操作，
            # squeeze函数的作用是压缩矩阵，去掉维度为1的维度
            # subgraph的作用是返回与node作为邻居的peak/gene索引。
            # np.squeeze(np.array(np.log(rna_ + 1)))作为每一个基因被选择到的概率,就是对一个细胞中的基因表达量取对数。
            gene_indices = subgraph(RNA_matrix.transpose(), node, neighbor,
                                     np.squeeze(np.array(np.log(rna_ + 1)))+degree_Rna)
            peak_indices = subgraph(ATAC_matrix.transpose(), node, neighbor,
                                    np.squeeze(np.array(np.log(ATAC_matrix[:, node].todense() + 1))) + degree_ATAC)
            # gene_indices = subgraph(RNA_matrix.transpose(), node, neighbor,
            #                         np.squeeze(np.array(np.log(rna_ + 1))))
            # peak_indices = subgraph(ATAC_matrix.transpose(), node, neighbor,
            #                         np.squeeze(np.array(np.log(ATAC_matrix[:, node].todense() + 1))))
            dic[node] = {'g': gene_indices, 'p': peak_indices}
            # gene_indices_all 存储的是batch1中所有细胞节点的gene邻居，同样，peak_indices_all存储的是batch1中所有细胞节点的peak邻居
            gene_indices_all = gene_indices_all + gene_indices
            peak_indices_all = peak_indices_all + peak_indices
            node_indices_all = node_ids[i * cell_size:(i + 1) * cell_size]
    else:
        for index, node in enumerate(node_ids[i * cell_size:]):
            rna_ = RNA_matrix1[:, node].todense()
            rna_[rna_ < 5] = 0
            gene_indices = subgraph(RNA_matrix.transpose(), node, neighbor,
                                    np.squeeze(np.array(np.log(rna_[:, node].todense() + 1))))
            peak_indices = subgraph(ATAC_matrix.transpose(), node, neighbor,
                                    np.squeeze(np.array(np.log(ATAC_matrix[:, node].todense() + 1))))
            dic[node] = {'g': gene_indices, 'p': peak_indices}
            gene_indices_all = gene_indices_all + gene_indices
            peak_indices_all = peak_indices_all + peak_indices
            node_indices_all = node_ids[i * cell_size:]

            gene_indices_all = list(set(gene_indices_all))
            peak_indices_all = list(set(peak_indices_all))
    h = dict()
    h['gene_index'] = gene_indices_all
    h['peak_index'] = peak_indices_all
    h['cell_index'] = node_indices_all
    return h
# neighbor=[20]是每个细胞的邻居数量
def batch_select_whole(RNA_matrix, ATAC_matrix, neighbor=[20], cell_size=30):
    print('We are currently in the process of partitioning the data into batches. Kindly wait for a moment, please.')
    # 生成随机样本，
    node_ids = np.random.choice(RNA_matrix.shape[1], size=RNA_matrix.shape[1], replace=False)
    # 对细胞进行划分batch，其中cell_size为每个batch的细胞数
    n_batch = math.ceil(node_ids.shape[0] / cell_size)
    indices_ss = []
    RNA_matrix1 = RNA_matrix
    dic = {}
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(singel, n, n_batch, RNA_matrix, node_ids, neighbor, ATAC_matrix, cell_size,dic) for n in tqdm(range(n_batch))}
        for future in concurrent.futures.as_completed(futures):
            indices_ss.append(future.result())
    return indices_ss, node_ids, dic


def softmax(x):
    return (np.exp(x) / np.exp(x).sum())


class LabelSmoothing(nn.Module):
    """NLL loss with label smoothing.
    """

    def __init__(self, smoothing=0.0):
        """Constructor for LabelSmoothing module.
        :param smoothing: Label smoothing factor
        """
        super(LabelSmoothing, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing

    def forward(self, x, target):
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        # loss = nll_loss
        return loss.mean()


def initial_clustering(RNA_matrix, custom_n_neighbors=None, n_pcs=40, custom_resolution=None, use_rep=None):
    print(
        '\tWhen the number of cells is less than or equal to 500, it is recommended to set the resolution value to 0.2.')
    print('\tWhen the number of cells is within the range of 500 to 5000, the resolution value should be set to 0.5.')
    print('\tWhen the number of cells is greater than 5000, the resolution value should be set to 0.8.')

    def segment_function(x):
        if x <= 500:
            return 0.1, 5
        elif x <= 5000:
            return 0.35, 10
        else:
            return 0.8, 20
    # transpose进行矩阵转置
    adata = ad.AnnData(RNA_matrix.transpose(), dtype='int32')

    # If the user did not provide a custom resolution or n_neighbors value, use the values calculated by segment_function
    if custom_resolution is None or custom_n_neighbors is None:
        resolution, n_neighbors = segment_function(adata.shape[0])
    else:
        resolution = custom_resolution
        n_neighbors = custom_n_neighbors
    # 归一化
    sc.pp.normalize_total(adata, target_sum=1e4)
    # 对低表达基因基因进行平滑处理，使其更加符合正态分布。提高训练的稳定性和效果
    sc.pp.log1p(adata)

    # Use the user-provided embedding if available, otherwise use n_pcs
    if use_rep is not None:
        adata.obsm['use_rep']=use_rep
        sc.pp.neighbors(adata, use_rep='use_rep', n_neighbors=n_neighbors)
    else:
        # 用以计算单细胞数据中细胞之间的邻居关系
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    # 执行leiden聚类算法
    sc.tl.leiden(adata, resolution)
    return adata.obs['leiden']


def purity_score(y_true, y_pred):
    """Purity score

    Args:
        y_true (np.ndarray): n*1 matrix, true labels
        y_pred (np.ndarray): n*1 matrix, predicted clusters

    Returns:
        float: Purity score
    """
    # Create a matrix to store the majority-voted labels
    y_voted_labels = np.zeros(y_true.shape)

    # Sort the labels
    # Some labels might be missing, e.g., a set {0,2} where 1 is missing
    # First, find the unique labels and then map them to an ordered set
    # E.g., {0,2} should be mapped to {0,1}
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    y_true = np.array(y_true, dtype='int64')

    # Update the unique labels
    labels = np.unique(y_true)

    # Set the number of bins to n_classes + 2 so that we can compute the actual
    # class occurrences between two consecutive bins
    # The larger bin is excluded: [bin_i, bin_i+1[
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        # Find the most frequent label in the cluster
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner

    y_true = np.array(y_true, dtype='int8')
    y_voted_labels = np.array(y_voted_labels, dtype='int8')
    return f1_score(y_true, y_voted_labels,average='micro'),accuracy_score(y_true, y_voted_labels), recall_score(y_true, y_voted_labels,average='micro'),y_true, y_voted_labels

def normalize(adata, highly_genes= 4000,cells = 10):
    print("start select HVGs")
    sc.pp.filter_genes(adata, min_cells = cells)
    # adata.X.astype(np.int32)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    # adata.X = adata.X / np.sum(adata.X, axis=1).reshape(-1, 1) * 10000
    # sc.pp.scale(adata, zero_center=False, max_value=10)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata
def Entropy(pred_label, true_label):
    e = 0
    for k in set(pred_label):
        en = 0
        pred_k = Counter(pred_label)[k]
        index_pred_k = pred_label == k
        for j in set(true_label):
            true_j = Counter(true_label)[j]
            intersection_kj = (true_label[index_pred_k] == j).sum()
            p = np.array(intersection_kj) / np.array(pred_k)
            if p != 0:
                en += np.log(p) * p
        e = e + en * pred_k / true_label.shape[0]
    return abs(e)

def CreateGra(RNA_matrix, ATAC_matrix, indices, id, device = 'cpu', target = True):
    '''
    创建图
    Args:
        RNA_matrix: gene expression Matrix
        ATAC_matrix: ATAC Matrix
        indices:：random sample indices
        id: batch id
        device: cpu or cuda
        target: create dircted or undirected graph

    Returns:

    '''
    Gra_chr = {}
    gene_index = indices[id]['gene_index']
    cell_index = indices[id]['cell_index']
    peak_index = indices[id]['peak_index']
    gene_feature = RNA_matrix[list(gene_index),]
    cell_feature = RNA_matrix[:, list(cell_index)].T
    # FIX
    cell_feature_1 = ATAC_matrix[:, list(cell_index)].T
    peak_feature = ATAC_matrix[list(peak_index),]
    # # normalize
    # gene_feature = np.log2(np.array(gene_feature.todense()) + 1)
    # cell_feature = np.log2(np.array(cell_feature.todense()) + 1)
    # cell_feature_1 = np.log2(np.array(cell_feature_1.todense()) + 1)
    # peak_feature =  np.log2(np.array(peak_feature.todense()) + 1)

    gene_feature = torch.tensor(np.array(gene_feature.todense()), dtype=torch.float32).to(device)
    cell_feature = torch.tensor(np.array(cell_feature.todense()), dtype=torch.float32).to(device)
    # FIX
    cell_feature_1 = torch.tensor(np.array(cell_feature_1.todense()), dtype=torch.float32).to(device)
    peak_feature = torch.tensor(np.array(peak_feature.todense()), dtype=torch.float32).to(device)
    node_feature = [cell_feature, gene_feature, peak_feature, cell_feature_1]

    gene_cell_sub = RNA_matrix[list(gene_index),][:, list(cell_index)]
    peak_cell_sub = ATAC_matrix[list(peak_index),][:, list(cell_index)]
    if target:
        gene_cell_edge_index1 = list(np.nonzero(gene_cell_sub)[0] + gene_cell_sub.shape[1]) + list(
            np.nonzero(gene_cell_sub)[1])
        gene_cell_edge_index2 = list(np.nonzero(gene_cell_sub)[1]) + list(
            np.nonzero(gene_cell_sub)[0] + gene_cell_sub.shape[1])
        gene_cell_edge_index = torch.LongTensor([gene_cell_edge_index1, gene_cell_edge_index2]).to(device)
        peak_cell_edge_index1 = list(
            np.nonzero(peak_cell_sub)[0] + gene_cell_sub.shape[0] + gene_cell_sub.shape[1]) + list(
            np.nonzero(peak_cell_sub)[1])
        peak_cell_edge_index2 = list(np.nonzero(peak_cell_sub)[1]) + list(
            np.nonzero(peak_cell_sub)[0] + gene_cell_sub.shape[0] + gene_cell_sub.shape[1])
        peak_cell_edge_index = torch.LongTensor([peak_cell_edge_index1, peak_cell_edge_index2]).to(device)

        edge_index = torch.cat((gene_cell_edge_index, peak_cell_edge_index), dim=1)

        node_type = torch.LongTensor(np.array(
            list(np.zeros(len(cell_index))) + list(np.ones(len(gene_index))) + list(
                np.ones(len(peak_index)) * 2))).to(device)
        # edge_type = torch.LongTensor(np.array(list(np.zeros(gene_cell_edge_index.shape[1]))+list(np.ones(peak_cell_edge_index.shape[1]) ))).to(device)
        # 定义四种边的类型：gene-cell，cell——gene，peak-cell,cell-peak
        edge_type = torch.LongTensor(np.array(list(np.zeros(np.nonzero(gene_cell_sub)[0].shape[0])) + list(
            np.ones(np.nonzero(gene_cell_sub)[1].shape[0])) + list(
            2 * np.ones(np.nonzero(peak_cell_sub)[0].shape[0])) + list(
            3 * np.ones(np.nonzero(peak_cell_sub)[1].shape[0])))).to(device)
    else:
        gene_cell_edge_index = torch.LongTensor(
            [np.nonzero(gene_cell_sub)[0] + gene_cell_sub.shape[1], np.nonzero(gene_cell_sub)[1]]).to(device)
        peak_cell_edge_index = torch.LongTensor(
            [np.nonzero(peak_cell_sub)[0] + gene_cell_sub.shape[0] + gene_cell_sub.shape[1],
             np.nonzero(peak_cell_sub)[1]]).to(device)
        edge_index = torch.cat((gene_cell_edge_index, peak_cell_edge_index), dim=1)
        node_type = torch.LongTensor(np.array(
            list(np.zeros(len(cell_index))) + list(np.ones(len(gene_index))) + list(
                np.ones(len(peak_index)) * 2))).to(device)
        edge_type = torch.LongTensor(np.array(
            list(np.zeros(gene_cell_edge_index.shape[1])) + list(np.ones(peak_cell_edge_index.shape[1])))).to(
            device)
    Gra_chr['node_feature'] = node_feature
    Gra_chr['edge_index'] = edge_index
    Gra_chr['node_type'] = node_type
    Gra_chr['edge_type'] = edge_type
    return Gra_chr, gene_cell_sub, peak_cell_sub

class NB(object):
    def __init__(self, theta=None, scale_factor=1.0):
        super(NB, self).__init__()
        self.eps = 1e-10
        self.scale_factor = scale_factor
        self.theta = theta

    def loss(self, y_true, y_pred, mean=True):
        y_pred = y_pred * self.scale_factor
        theta = torch.minimum(self.theta, torch.tensor(1e6))
        t1 = torch.lgamma(theta + self.eps) + torch.lgamma(y_true + 1.0) - torch.lgamma(y_true + theta + self.eps)
        t2 = (theta + y_true) * torch.log(1.0 + (y_pred / (theta + self.eps))) + (
                y_true * (torch.log(theta + self.eps) - torch.log(y_pred + self.eps)))
        final = t1 + t2
        final = _nan2inf(final)
        if mean:
            final = torch.mean(final)
        return final

class ZINB(NB):
    def __init__(self, pi, ridge_lambda=0.0, **kwargs):
        super().__init__(**kwargs)
        self.pi = pi
        self.ridge_lambda = ridge_lambda

    def loss(self, y_true, y_pred, mean=True):
        scale_factor = self.scale_factor
        eps = self.eps
        theta = torch.minimum(self.theta, torch.tensor(1e6))
        nb_case = super().loss(y_true, y_pred, mean=False) - torch.log(1.0 - self.pi + eps)
        y_pred = y_pred * scale_factor
        zero_nb = torch.pow(theta / (theta + y_pred + eps), theta)
        zero_case = -torch.log(self.pi + ((1.0 - self.pi) * zero_nb) + eps)
        result = torch.where(torch.lt(y_true, 1e-8), zero_case, nb_case)
        ridge = self.ridge_lambda * torch.square(self.pi)
        result += ridge
        if mean:
            result = torch.mean(result)
        result = _nan2inf(result)
        return result

def _nan2inf(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x) + np.inf, x)

def calculate_fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn)
    return fpr