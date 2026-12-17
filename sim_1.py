#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys
import scHCTF
from scHCTF.conv import *
from scHCTF.egrn import *
from scHCTF.model import *
from scHCTF.utils import *
import anndata as ad
from collections import Counter
import copy
import dill
from functools import partial
import json
import math
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import multiprocessing as mp
import numpy as np
import os
import pandas as pd
from operator import itemgetter
import random
import scipy.sparse as sp
from scipy.io import mmreadHCTF
from scipy.sparse import hstack, vstack, coo_matrix
import seaborn as sb
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.decomposition import SparsePCA
from sklearn.metrics import accuracy_score
from sklearn.metrics.cluster import normalized_mutual_info_score
import time
import torch
import torch.cuda as cuda
from torch import nn
from torch.autograd import Variable
import torch.distributions as D
import torch.nn.functional as F
import torch_geometric.data as Data
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, uniform
from torch_geometric.utils import softmax as Softmax
from torchmetrics.functional import pairwise_cosine_similarity
from sklearn.metrics import silhouette_score
import warnings
from warnings import filterwarnings
import xlwt
import argparse
from tqdm import tqdm
import scanpy as sc
import wandb
from datetime import datetime
from scipy.sparse import csr_matrix,csc_matrix
from scipy import sparse
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
# from balanced_clustering import balanced_adjusted_rand_index,balanced_adjusted_mutual_info
filterwarnings("ignore")
seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

parser = argparse.ArgumentParser(description='Training GNN on gene cell graph')
parser.add_argument('--fi', type=int, default=0)
parser.add_argument('--labsm', type=float, default=0.3)
parser.add_argument('--wd', type=float, default=0.1)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--n_hid', type=int, default=104)
parser.add_argument('--nheads', type=int, default=8)
parser.add_argument('--nlayers', type=int, default=3)
parser.add_argument('--cell_size', type=int, default=50)
parser.add_argument('--neighbor', type=int, default=20)
parser.add_argument('--egrn', type=bool, default=True)
parser.add_argument('--output_file', type=str, default='./output')
args = parser.parse_args([])

output_file = args.output_file
fi = args.fi
labsm = args.labsm
lr = args.lr
wd = args.wd
n_hid = args.n_hid
nheads = args.nheads
nlayers = args.nlayers
cell_size = args.cell_size
neighbor = args.neighbor
egrn = args.egrn

base_dir = '/opt/data/private/'

# Get all subdirectories
subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

# Create empty DataFrame to store results
results_df = pd.DataFrame(columns=['Silhouette', 'Calinski-Harabasz', 'Davies-Bouldin', 
                                 'ARI', 'Precision', 'NMI', 'Entropy', 'F1', 'Recall','BARI','BAMI'])

# Sort subdirectories by name before processing
# subdirs = sorted(subdirs)[:20]
subdirs=["Tutorial_example"]
for subdir in sorted(subdirs):
    print(f"\nProcessing directory: {subdir}")
    
    data_dir = os.path.join(base_dir, subdir)
    os.chdir(data_dir)

    # Read data files
    peak_cell = sparse.load_npz('ATAC.npz')
    gene_cell = sparse.load_npz('RNA.npz')
    true_label = np.load('label500.npy', allow_pickle=True)
    gene_names = pd.DataFrame(np.load('gene_name.npy', allow_pickle=True))
    peak_names = pd.DataFrame(np.load('peak_name.npy', allow_pickle=True))
    
    gene_adata = ad.AnnData(pd.DataFrame(gene_cell.toarray().T,columns=gene_names.iloc[:,0]))
    peak_adata = ad.AnnData(pd.DataFrame(peak_cell.toarray().T,columns=peak_names.iloc[:,0]))
    gene_adata = normalize(gene_adata, highly_genes=4000,cells=10)
    peak_adata = normalize(peak_adata, highly_genes=4000,cells=10)

    RNA_matrix = csr_matrix(gene_adata.X).T
    ATAC_matrix = csr_matrix(peak_adata.X).T

    cell_num = RNA_matrix.shape[1]
    gene_num = RNA_matrix.shape[0]
    peak_num = ATAC_matrix.shape[0]

    device = torch.device("cuda" if cuda.is_available() else "cpu")
    print('Using device:', device)

    # Clustering result by scanpy
    initial_pre = initial_clustering(RNA_matrix)
    cluster_ini_num = len(set(initial_pre))
    ini_p1 = [int(i) for i in initial_pre]

    # Partition the data into batches
    indices, Node_Ids, dic = batch_select_whole(RNA_matrix, ATAC_matrix, neighbor=[neighbor], cell_size=cell_size)
    n_batch = len(indices)
    Node_Ids = []
    for ind in range(len(indices)):
        cell_index = list(indices[ind]['cell_index'])
        Node_Ids += cell_index
    Node_Ids = np.array(Node_Ids).reshape(-1,)

    node_model = NodeDimensionReduction(RNA_matrix, ATAC_matrix, indices, ini_p1, n_hid=n_hid, n_heads=nheads,
                                      n_layers=nlayers, labsm=labsm, lr=lr, wd=wd, device=device, 
                                      num_types=3, num_relations=4, epochs=100,cell_n = cell_num)
    gnn,cell_emb,gene_emb,peak_emb,h = node_model.train_model(n_batch=n_batch)

  
    result = scHCTF_pred(RNA_matrix, ATAC_matrix, gnn=gnn, indices=indices,
                        nodes_id=Node_Ids, cell_size=cell_size, device=device)
    
    pred_label = result['pred_label']
    cell_embedding = result['cell_embedding']
    
    print(true_label[Node_Ids][np.where(result['pred_label'] == 1)])
    print(Counter(pred_label))
    
    f1_score, p_score, recall_score, labels, vote_label = purity_score(np.array(true_label[Node_Ids]), pred_label)
    e = Entropy(np.array(pred_label, dtype='int64'), np.array(labels, dtype='int64'))
    NMI = normalized_mutual_info_score(true_label[Node_Ids], vote_label)
    try:
        silhouette = silhouette_score(cell_embedding, pred_label)
        ch_score = calinski_harabasz_score(cell_embedding, pred_label)
        db_score = davies_bouldin_score(cell_embedding, pred_label)
        ari = adjusted_rand_score(true_label[Node_Ids], pred_label)
        # BARI = balanced_adjusted_rand_index(true_label[Node_Ids],labels)
        # BAMI = balanced_adjusted_mutual_info(true_label[Node_Ids],labels)
    except ValueError:  # Catching error when clustering results in a single class
        silhouette = 0
        ch_score = 0
        db_score = 0
        ari = 0
    
    print("Silhouette Score: %.4f" % silhouette)
    print("Calinski-Harabasz Score: %.4f" % ch_score)
    print("Davies-Bouldin Score: %.4f" % db_score)
    print("Adjusted Rand Index: %.4f" % ari)
    print("precision:%.4f" % p_score)
    print("NMI:%.4f" % normalized_mutual_info_score(true_label[Node_Ids], labels))
    print("Entropy:%.4f" % e)
    print("f1_score:%.4f" % f1_score)
    print("recall_score:%.4f" % recall_score)
    # print("BARI_score:%.4f" % balanced_adjusted_rand_index(true_label[Node_Ids],labels))
    # print("recall_score:%.4f" % balanced_adjusted_mutual_info(true_label[Node_Ids],labels))
    # Add results to DataFrame
    np.savetxt('pred_label.txt', pred_label, fmt='%d')
    np.savetxt('Node_Ids.txt', Node_Ids, fmt='%d')
    results_df.loc[subdir] = [silhouette, ch_score, db_score, ari, p_score, 
                             normalized_mutual_info_score(true_label[Node_Ids], labels),
                             e, f1_score, recall_score,BARI,BAMI]
# Save results to Excel file
results_df.to_csv(os.path.join(base_dir, 'clustering_results.csv'))
    