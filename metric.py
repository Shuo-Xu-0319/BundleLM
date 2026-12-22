import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch.nn.functional as F
import json
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_distances

class Evaluator:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.metric2func = {
            'recall': self.recall_at_k,
            'precision': self.prec_at_k,
            'hit': self.hit_at_k,
            'hitf': self.hitf_at_k,
            'distance': self.dist_at_k,
            'oas': self.oas_at_k 
        }

        self.maxk = max(config['topk'])
        self.feature = torch.tensor(np.load(f"/model/tteng/GPC/datasets_v1/BundleConstruction/snapshots/cd4ca80e829c1a520f5ccdb228177b99f6caef1f/{config['dataset']}/{config['feature_type']}_pca.npy"))
        self.id2token = json.load(open(f"/model/tteng/GPC/datasets_v1/BundleConstruction/snapshots/cd4ca80e829c1a520f5ccdb228177b99f6caef1f/{config['dataset']}/{config['feature_type']}_token.json", 'r'))
        self.token2id = {tuple(v): k for k, v in self.id2token.items()}


    def hit_at_k(self, preds, k, labels):
        hits = []
        for i in range(len(labels)):
            hit_count=0
            matched = False
            for j in range(k):
                if any(item in preds[i][j] for item in labels[i]):
                    matched = True
                    break       
            if matched:
                hit_count = 1
            hits.append(hit_count)
        return torch.tensor(hits, dtype=torch.float32)

    def hitf_at_k(self, preds, k, labels):
        hitfs = []
        for i in range(len(labels)):
            hitf_count=0
            for j in range(k):
                if preds[i][j].tolist() == labels[i].tolist():
                    hitf_count = 1
                    break            
            hitfs.append(hitf_count)
        return torch.tensor(hitfs, dtype=torch.float32)

    def recall_at_k(self, preds, k, labels):
        recalls = []
        for i in range(len(labels)):
            set_pred_union = set()
            for j in range(k):
                # set_pred_union.update(tuple(preds[i][j].tolist()))  
                set_pred_union.add(tuple(preds[i][j].flatten().tolist()))
            set_label = { tuple(np.array(labels[i]).flatten().tolist()) }
            _recall = len(set_pred_union & set_label) / len(set_label)
            recalls.append(_recall)

        return torch.tensor(recalls, dtype=torch.float32)

        
    def prec_at_k(self, preds, k, labels):
        precs = []
        for i in range(len(labels)):
            prec_count = 0
            for j in range(k):
                prec_count = prec_count + 1 if preds[i][j].tolist() == labels[i].tolist() else prec_count
            prec = prec_count / k 
            precs.append(prec)
        return torch.tensor(precs, dtype=torch.float32)


    def hgd_dist(self, pred, label, distance_type='cosine'):
        """
        最小图匹配距离（Hungarian Matching Distance）
        """
        pred_feat = []
        label_feat = []

        for i in range(len(pred)):
            tid = int(self.token2id[tuple(pred[i].tolist())])
            pred_feat.append(self.feature[tid])
        
        for j in range(len(label)):
            tid = int(self.token2id[tuple(label[j].tolist())])
            label_feat.append(self.feature[tid])

        pred_feat = np.stack(pred_feat)  # [n, d]
        label_feat = np.stack(label_feat)  # [n, d]

        if distance_type == 'cosine':
            dist_matrix = cosine_distances(pred_feat, label_feat)  
        elif distance_type == 'l2':
            dist_matrix = np.linalg.norm(pred_feat[:, None, :] - label_feat[None, :, :], axis=2)  
        else:
            raise ValueError("Unsupported distance type. Use 'cosine' or 'l2'.")

        row_ind, col_ind = linear_sum_assignment(dist_matrix)
        total_dist = dist_matrix[row_ind, col_ind].sum()

        return total_dist

    
    def dist_at_k(self, preds, k, labels, distance_type="cosine"):
        """
        对每个预测图与真实图的距离，返回最大值、最小值、均值、方差
        """
        max_list, min_list, mean_list, var_list = [], [], [], []

        for i in range(len(labels)):
            distances = []
            for j in range(k):
                # preds[i][j] 和 labels[i] 两个图的距离
                dist = 0
                for m in range(preds.shape[2]):
                    pred_item_feat = self.feature[int(self.token2id[tuple(preds[i][j][m].tolist())])]
                    label_item_feat = self.feature[int(self.token2id[tuple(labels[i][m].tolist())])]
                    if distance_type=="cosine":
                        dist+=(1-np.dot(pred_item_feat,label_item_feat)/(np.linalg.norm(pred_item_feat)*np.linalg.norm(label_item_feat)))
                    else: #l2 distance
                        dist+=np.linalg.norm(pred_item_feat-label_item_feat)
                distances.append(dist)
            distances = torch.tensor(distances, dtype=torch.float32)
            max_list.append(distances.max())
            min_list.append(distances.min())
            mean_list.append(distances.mean())
            var_list.append(distances.var())

        return {
            "dist_max": torch.tensor(max_list),
            "dist_min": torch.tensor(min_list),
            "dist_mean": torch.tensor(mean_list),
            "dist_var": torch.tensor(var_list)
        }
        
    def oas_at_k(self,preds,k,labels,distance_type="cosine"):
        max_list, min_list, mean_list, var_list = [], [], [], []

        for i in range(len(labels)):
            distances = []
            for j in range(k):
                # preds[i][j] 和 labels[i] 两个图的距离
                dist = self.hgd_dist(preds[i][j],labels[i],distance_type)               
                distances.append(dist)
            distances = torch.tensor(distances, dtype=torch.float32)
            max_list.append(distances.max())
            min_list.append(distances.min())
            mean_list.append(distances.mean())
            var_list.append(distances.var())

        return {
            "oas_max": torch.tensor(max_list),
            "oas_min": torch.tensor(min_list),
            "oas_mean": torch.tensor(mean_list),
            "oas_var": torch.tensor(var_list)
        }

    
    def retrive_item(self,preds,labels):
        """
        besed on preds component semantic id, retrieve the item semantic id.
        1. candidate item pool(len(labels)*100): items in labels + randomly sampled items from the dataset
        2. preds component semantic id-->feature, candidate items sid-->feature, nearest neighbor search len(labels) items
        3. searched items' semantic id as preds and return
        """
        token_values_set = set(self.token2id.values())
        
        pred_items = np.zeros(preds.shape, dtype=int)
        for i in range(len(labels)):
            label_items = set()
            for j in range(labels.shape[1]):
                label_items.add(self.token2id[tuple(labels[i][j].tolist())])
            remaining_items = token_values_set - label_items
                        
            for m in range(preds.shape[1]):
                candidate_items = list(label_items) + np.random.choice(list(remaining_items), size=len(labels[i])*100-len(labels[i]), replace=False).tolist()
                assert len(candidate_items)==len(labels[i])*100
                candidate_items = [int(id) for id in candidate_items]
                for k in range(preds.shape[2]):     
                    candidate_feature = self.feature[candidate_items]
                    try:
                        comp_token = self.token2id[tuple(preds[i][m][k].tolist())]
                        feature = self.feature[int(comp_token)]
                    except:
                        feature = self.tokenizer._token_to_feature(preds[i][m][k].tolist())
                    similarities = cosine_similarity(feature.reshape(1, -1), candidate_feature)            
                    
                    idx = candidate_items[np.argmax(similarities)]
                    pred_items[i, m, k] = self.id2token[str(idx)]
                    candidate_items.remove(idx)
        return pred_items

            
    def calculate_metrics(self, preds, labels):
        preds = preds[:,:,1:-1].reshape(preds.shape[0],preds.shape[1],2,-1)
        labels_item = labels[:,1:-1].reshape(labels.shape[0],2,-1)
        
        preds_item = self.retrive_item(preds, labels_item)
        results = {}
        
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                metric_func = self.metric2func[metric]
                result = metric_func(preds_item, k, labels_item)
                
                if isinstance(result, dict):
                    for sub_metric, tensor in result.items():
                        results[f"{sub_metric}@{k}"] = tensor
                else:
                    results[f"{metric}@{k}"] = result
        return results

