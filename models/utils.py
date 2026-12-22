from typing import OrderedDict
import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import update_bn
import ipdb

eps = 1e-9


def to_tensor(graph):
    graph = graph.tocoo()
    values = graph.data
    indices = np.vstack((graph.row, graph.col))
    graph = torch.sparse.FloatTensor(torch.LongTensor(
        indices), torch.FloatTensor(values), torch.Size(graph.shape))
    return graph


class SublayerConnection(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.conf = {
            "dim": 64,
            "residual": False,
            "layernorm": False,
            "dropout": 0,
            "device": None
        }

        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf['device']
        self.ln = nn.LayerNorm(
            self.conf["dim"], eps=eps, elementwise_affine=False).to(self.device)
        self.dropout = nn.Dropout(self.conf['dropout'])

    def forward(self, x, sublayer):
        if self.conf['layernorm']:
            x = self.ln(x)
        y = self.dropout(sublayer(x))
        y += x if self.conf["residual"] else 0
        return y


class SelfAttention(nn.Module):
    def __init__(self, conf, data={}):
        super().__init__()
        self.conf = {
            "dim": 64,
            "n_head": 1,
            "device": None,
            "w_v": False,
            "layernorm": False,
            "ffn": False,
            "residual": False,
            "dropout_ratio": 0,
            "causal": False,
        }

        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf["device"]

        self.w_q = nn.Linear(
            self.conf['dim'], self.conf['dim'], bias=False).to(self.device)
        self.w_k = nn.Linear(
            self.conf['dim'], self.conf['dim'], bias=False).to(self.device)

        if self.conf["w_v"]:
            self.w_v = nn.Linear(
                self.conf['dim'], self.conf['dim'], bias=False).to(self.device)

        self.ln = nn.LayerNorm(
            self.conf["dim"], eps=eps, elementwise_affine=False).to(self.device)

        self.dropout = nn.Dropout(self.conf['dropout_ratio'])

        if self.conf["ffn"]:
            self.ffn = nn.Sequential(OrderedDict([
                ('w1', nn.Linear(self.conf["dim"], self.conf["dim"]*2)),
                ('act1', nn.ReLU()),
                ('w2', nn.Linear(self.conf["dim"]*2,  self.conf["dim"])),
            ])).to(self.device)

    def multiHeadAttention(self, x, mask, dims):
        bs, heads, n_token, d = dims
        # ipdb.set_trace()

        if self.conf['layernorm']:
            x = self.ln(x)

        q = self.w_q(x)  # torch.Size([256, 7, 64])
        k = self.w_k(x)

        if self.conf["w_v"]:
            v = self.w_v(x)
        else:
            v = x

        q = q.view(bs, n_token, heads, d//heads).transpose(2, 1)  # torch.Size([256, 1, 7, 64])
        k = k.view(bs, n_token, heads, d//heads).transpose(2, 1)
        A = q.mul(d ** -0.5) @ k.transpose(-2, -1)  # torch.Size([256, 1, 7, 7])

        # 加入下三角 causal mask（保证第 t 个 token 只能看到 <=t）
        if self.conf.get("causal", False):
            causal_mask = torch.triu(torch.ones(n_token, n_token, device=x.device), diagonal=1).bool()
            A = A.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        att = A.masked_fill(mask.view(bs, 1, 1, n_token), -1e9)
        att = att.softmax(dim=-1)

        v = v.view(bs, n_token, heads, d//heads).transpose(2, 1)  # torch.Size([256, 1, 7, 64])
        y = att @ v  # [bs, N_bundle, heads, n_token, d'] = torch.Size([256, 1, 7, 64])

        y = y.transpose(2, 1).contiguous().view(bs, n_token, d)  # torch.Size([256, 7, 64])

        y += x if self.conf["residual"] else 0

        if self.conf["ffn"]:
            x = y
            if self.conf['layernorm']:
                x = self.ln(x)
            y = self.ffn(x)

            y += x if self.conf["residual"] else 0

        return y

    def forward(self, x, mask, dims, is_causal=True):
        if is_causal is not None:
            self.conf['causal'] = is_causal
        # if not is_causal:
        #     ipdb.set_trace()
        bs, heads, n_token, d = dims
        assert tuple(x.shape) == (bs, n_token, d)
        assert tuple(mask.shape) == (bs, 1, n_token)
        x = self.dropout(self.multiHeadAttention(x, mask, dims))

        return x


class TransformerEncoder(nn.Module):
    def __init__(self, conf, data):
        super(TransformerEncoder, self).__init__()
        self.conf = {
            "n_layer": 3,
            "dim": 64,
            "num_sequence": None,
            "num_token": 200,
            "n_head": 1,
            "dropout_ratio": 0,
            "data_path": None,
            "dataset": None,
            "layernorm": True,
            "ffn": False,
            "w_v": False,
            "residual": False,
            "device": None,
            "tag": ""
        }

        self.data = {
            "sp_graph": None,
        }
        for i in conf:
            self.conf[i] = conf[i]
        self.device = self.conf["device"]
        for i in data:
            self.data[i] = data[i]

        self.sp_graph = self.data["sp_graph"]
        self.num_sequence = self.conf["num_sequence"]

        self.attn_encode = nn.ModuleList([
            SelfAttention(conf=self.conf) for _ in range(self.conf["n_layer"])
        ])

        self.dropout = nn.Dropout(p=self.conf["dropout_ratio"])



    def forward(self, x, mask, is_mean = False, force_causal=None):
        # x: [bs, n_token, d] = torch.Size([256, 7, 64])
        # mask: [bs, n_token] = torch.Size([256, 1, 7])
        bs = x.shape[0]

        len = (~mask).sum(dim=-1).unsqueeze(-1)  # [bs, 1]
        mask = mask.unsqueeze(-2)  # [bs, 1, n_token]
        n_token = mask.shape[-1]  #几个item

        dims = (
            bs,
            self.conf["n_head"],
            n_token,
            self.conf["dim"]
        )
        # ipdb.set_trace()
        for layer in range(self.conf['n_layer']):
            x = self.attn_encode[layer](
                x,
                mask=mask,
                dims=dims,
                is_causal=self.training if force_causal is None else force_causal
            )
        # ipdb.set_trace()


        x = x.masked_fill(mask.view(bs, n_token, 1), 0)

        # 测试的时候直接根据输入的得到整个捆绑表示
        if is_mean:
            y = x.sum(-2) / (len + eps)  # mean-pooling, [bs, n_token, d]
            return y.squeeze()  # [bs, d]return y

        return x  # 在模型中我分别对前k个求和以预测第k+1个
