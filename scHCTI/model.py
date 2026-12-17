import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import *
from .utils import *
from .egrn import *
from sklearn.preprocessing import MinMaxScaler
# import wandb
class GNN_from_raw(nn.Module):
    def __init__(self, in_dim, n_hid, num_types, num_relations, n_heads, n_layers, cell_num,dropout=0.3, conv_name='hgt',
                 prev_norm=True, last_norm=True):
        super(GNN_from_raw, self).__init__()
        self.gcs = nn.ModuleList()
        self.num_types = num_types
        self.in_dim = in_dim
        self.n_hid = n_hid
        self.adapt_ws = nn.ModuleList()
        self.drop = nn.Dropout(dropout)
        self.embedding1 = nn.ModuleList()
        self.update_cell = nn.ModuleList()
        self.cluster_func = nn.Linear(n_hid, 104)
        self.activation = nn.Tanh()
        self.update_cell.append(nn.Linear(in_dim[0],out_features=256))
        self.update_cell.append(nn.Linear(in_dim[3],out_features=256))
        self.update_cell.append(nn.Linear(512,256))
        self.decoder_cell = decoder(4000,104,512)
        self.decoder_gene = decoder(cell_num,104,256)
        self.decoder_peak = decoder(cell_num,104,256)
        for ti in range(num_types):
            self.embedding1.append(nn.Linear(in_dim[ti], 256))
        for t in range(num_types):
            self.adapt_ws.append(nn.Linear(256, n_hid))

        for l in range(n_layers - 1):
            self.gcs.append(
                GeneralConv(conv_name, n_hid, n_hid, num_types, num_relations, n_heads, dropout, use_norm=prev_norm))
        self.gcs.append(
            GeneralConv(conv_name, n_hid, n_hid, num_types, num_relations, n_heads, dropout, use_norm=last_norm))

    def encode(self, x, t_id):
        h1 = self.embedding1[t_id](x)
        return F.relu(h1)
    def update_emb(self,cell_gene,cell_peak):
        cell_embedding = F.relu(torch.cat((self.update_cell[0](cell_gene),self.update_cell[1](cell_peak)),dim=1))
        cell_embedding = self.update_cell[2](cell_embedding)
        return F.relu(cell_embedding)
    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight, mode='fan_in',nonlinearity='relu')
        print("模型已经完成参数初始化")
    def forward(self, node_feature, node_type, edge_index, edge_type):
        node_embedding = []
        for t_id in range(self.num_types):
            if t_id == 0:
                node_embedding += list(self.update_emb(node_feature[0],node_feature[3]))
            else:
                node_embedding += list(self.encode(node_feature[t_id], t_id))
        node_embedding = torch.stack(node_embedding)
        res = torch.zeros(node_embedding.size(0), self.n_hid).to(node_feature[0].device)
        for t_id in range(self.num_types):
            idx = (node_type == int(t_id))
            if idx.sum() == 0:
                continue
            # Update result matrix
            res[idx] = torch.tanh(self.adapt_ws[t_id](node_embedding[idx]))
        meta_xs = self.drop(res)
        del res
        # self.enforce(meta_xs,edge_index)
        # z下面这些代码可能会导致问题
        # model = GCN_source(104, 104).to(meta_xs.device)
        # meta_xs = model.forward(meta_xs, edge_index)
        for gc in self.gcs:
            meta_xs = gc(meta_xs, node_type, edge_index, edge_type)
        meta_xs = self.cluster_func(meta_xs)
        return meta_xs


class Net(nn.Module):
    def __init__(self, dim_in, dim_out):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(dim_in, dim_out)
        self.activation = nn.Tanh()
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return x


class NodeDimensionReduction(nn.Module):
    def __init__(self, RNA_matrix, ATAC_matrix, indices, ini_p1, n_hid, n_heads,
                 n_layers, labsm, lr, wd, device, cell_n,num_types=3, num_relations=4, epochs=30):
        super(NodeDimensionReduction, self).__init__()
        self.RNA_matrix = RNA_matrix
        self.ATAC_matrix = ATAC_matrix
        self.indices = indices
        self.ini_p1 = ini_p1
        self.in_dim = [RNA_matrix.shape[0], RNA_matrix.shape[1], ATAC_matrix.shape[1],ATAC_matrix.shape[0]]
        self.n_hid = n_hid
        self.num_types = num_types
        self.num_relations = num_relations
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.labsm = labsm
        self.lr = lr
        self.wd = wd
        self.device = device
        self.epochs = epochs
        # LabelSmoothing函数的主要作用是为了减少过拟合的风险
        self.LabSm = LabelSmoothing(self.labsm)
        # gnn构建起的是基于transformer的图神经网络框架
        self.gnn = GNN_from_raw(in_dim=self.in_dim,
                                n_hid=self.n_hid,
                                num_types=self.num_types,
                                num_relations=self.num_relations,
                                n_heads=self.n_heads,
                                n_layers=self.n_layers,
                                cell_num=cell_n,
                                dropout=0.3).to(self.device)
        self.gnn.initialize_weights()
        # gnn.parameters()返回的是模型中可学习的参数，即权重和偏置,即优化其中的参数
        self.optimizer = torch.optim.AdamW(self.gnn.parameters(), lr=self.lr,weight_decay=self.wd)
        # 这个函数是一个类方法，用于创建一个学习率衰减调度器。它将与一个优化器对象关联，并在验证损失停滞不前时将学习率减少一半。
        # 它设置了一个耐心参数，表示在多少次验证中损失都没有改善才会触发学习率衰减，以及一个模式参数，表示是找最小损失还是最大损失
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', factor=0.5, patience=5,
                                                                    verbose=True)

    def train_model(self, n_batch):
        print('The training process for the NodeDimensionReduction model has started. Please wait.')
        for epoch in tqdm(range(self.epochs)):
            for batch_id in np.arange(n_batch):
                cell_index = self.indices[batch_id]['cell_index']
                Graph, gene_cell_sub, peak_cell_sub = CreateGra(self.RNA_matrix, self.ATAC_matrix, self.indices, id=batch_id, device=self.device)
                # Graph2,_,_ = CreateGra(self.RNA_matrix, self.ATAC_matrix, self.indices, id=batch_id, device=self.device,target=False)
                # edge_index_GCN = Graph2['edge_index']
                l = torch.LongTensor(np.array(self.ini_p1)[cell_index]).to(self.device)
                node_feature, edge_index, edge_type, node_type = Graph['node_feature'], Graph['edge_index'], Graph['edge_type'], Graph['node_type']
                node_rep = self.gnn.forward(node_feature, node_type,
                                            edge_index,
                                            edge_type).to(self.device)
                cell_emb = node_rep[node_type == 0]
                gene_emb = node_rep[node_type == 1]
                peak_emb = node_rep[node_type == 2]
                pi_cell, disp_cell, mean_cell = self.gnn.decoder_cell(cell_emb)
                pi_gene, disp_gene, mean_gene = self.gnn.decoder_gene(gene_emb)
                pi_peak, disp_peak, mean_peak = self.gnn.decoder_peak(peak_emb)
                cell_zinb_loss = ZINB(pi_cell, theta=disp_cell, ridge_lambda=0).loss(node_feature[0], mean_cell)
                cell_zinb_loss2 = ZINB(pi_gene, theta=disp_gene, ridge_lambda=0).loss(node_feature[1], mean_gene)
                peak_zinb_loss = ZINB(pi_peak, theta=disp_peak, ridge_lambda=0).loss(node_feature[2], mean_peak)
                zinb_loss = cell_zinb_loss + cell_zinb_loss2 + peak_zinb_loss
                loss_cluster = self.LabSm(cell_emb, l)
                lll = 0
                # l = l.view(-1).tolist()
                g = [int(i) for i in l]
                lll = 0.0
                for i in set(g):
                    h = cell_emb[[j for j in g if j == i]]
                    n = h.shape[0]
                    idx1 = torch.arange(n).repeat_interleave(n)
                    idx2 = torch.arange(n).repeat(n)
                    sim_matrix = F.cosine_similarity(h[idx1], h[idx2]).view(n, n)
                    ll = sim_matrix.mean()
                    lll += ll
                lll = lll
                loss = loss_cluster - lll + zinb_loss# - lll
                # wandb.log({
                #     'loss':loss,
                #     'loss_zinb':zinb_loss,
                #     'loss_cluster': loss_cluster,
                #     'lll':lll,
                #     'epoch':epoch
                # })
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            self.scheduler.step(loss)
        print('The training for the NodeDimensionReduction model has been completed.')
        return self.gnn, cell_emb, gene_emb, peak_emb, h
def scHCTF_pred(RNA_matrix, ATAC_matrix, gnn, indices, nodes_id, cell_size, device):
    n_batch = math.ceil(nodes_id.shape[0] / cell_size)
    embedding = []
    l_pre = []
    result = {}
    with torch.no_grad():
        for batch_id in tqdm(range(n_batch)):
            cell_index = indices[batch_id]['cell_index']
            Graph, gene_cell_sub, peak_cell_sub = CreateGra(RNA_matrix, ATAC_matrix, indices,
                                                            id=batch_id, device=device)
            # Graph2,_,_ = CreateGra(self.RNA_matrix, self.ATAC_matrix, self.indices, id=batch_id, device=self.device,target=False)
            # edge_index_GCN = Graph2['edge_index']
            node_feature, edge_index, edge_type, node_type = Graph['node_feature'], Graph['edge_index'], Graph[
                'edge_type'], Graph['node_type']
            node_rep = gnn.forward(node_feature, node_type,
                                          edge_index,
                                          edge_type).to(device)
            cell_emb = node_rep[node_type == 0]
            gene_emb = node_rep[node_type == 1]
            peak_emb = node_rep[node_type == 2]
            # classify = Classifier(cell_emb.shape[1], len(set(l_pre)))
            # classify.forward(cell_emb)
            # If the device is CUDA, copy the tensor to CPU memory
            if device.type == "cuda":
                cell_emb = cell_emb.cpu()
            # It is now safe to convert the tensor to a NumPy array
            embedding.append(cell_emb.detach().numpy())

            # cell_pre = list(F.log_softmax(cell_emb,dim=-1).argmax(dim=1).detach().numpy())
            cell_pre = list(cell_emb.argmax(dim=1).detach().numpy())
            l_pre.extend(cell_pre)

    cell_embedding = np.vstack(embedding)
    cell_clu = np.array(l_pre)

    scHCTF_result = {'pred_label': cell_clu, 'cell_embedding': cell_embedding}
    return scHCTF_result