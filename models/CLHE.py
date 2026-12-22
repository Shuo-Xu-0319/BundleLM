import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils import TransformerEncoder
from collections import OrderedDict
import ipdb
from torch.special import logit
from torch.distributions import Categorical

eps = 1e-9


def init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Parameter):
        nn.init.xavier_uniform_(m)


def recon_loss_function(recon_x, x):
    negLogLike = torch.sum(F.log_softmax(recon_x, 1) * x, -1) / x.sum(dim=-1)
    negLogLike = -torch.mean(negLogLike)
    return negLogLike


infonce_criterion = nn.CrossEntropyLoss()


def cl_loss_function(a, b, temp=0.2):
    a = nn.functional.normalize(a, dim=-1)
    b = nn.functional.normalize(b, dim=-1)
    logits = torch.mm(a, b.T)
    logits /= temp
    labels = torch.arange(a.shape[0]).to(a.device)
    return infonce_criterion(logits, labels)


class HierachicalEncoder(nn.Module):
    def __init__(self, conf, raw_graph, features):
        super(HierachicalEncoder, self).__init__()
        self.conf = conf
        device = self.conf["device"]
        self.device = device
        self.num_user = self.conf["num_users"]
        self.num_bundle = self.conf["num_bundles"]
        self.num_item = self.conf["num_items"]
        # support end_token by extending num_item by 1
        # self.end_token = self.num_item  # end_token index
        # self.num_item += 1
        self.pad = self.num_item + 1
        self.embedding_size = 64
        self.ui_graph, self.bi_graph_train, self.bi_graph_seen = raw_graph
        self.attention_components = self.conf["attention"]

        self.content_feature, self.text_feature, self.cf_feature = features

        items_in_train = self.bi_graph_train.sum(axis=0, dtype=bool)
        self.warm_indices = torch.LongTensor(
            np.argwhere(items_in_train)[:, 1]).to(device)
        self.cold_indices = torch.LongTensor(
            np.argwhere(~items_in_train)[:, 1]).to(device)

        # MM >>>
        self.content_feature = nn.functional.normalize(
            self.content_feature, dim=-1)
        self.text_feature = nn.functional.normalize(self.text_feature, dim=-1)

        def dense(feature):
            module = nn.Sequential(OrderedDict([
                ('w1', nn.Linear(feature.shape[1], feature.shape[1])),
                ('act1', nn.ReLU()),
                ('w2', nn.Linear(feature.shape[1], 256)),
                ('act2', nn.ReLU()),
                ('w3', nn.Linear(256, 64)),
            ]))

            for m in module:
                init(m)
            return module

        # encoders for media feature
        self.c_encoder = dense(self.content_feature)
        self.t_encoder = dense(self.text_feature)

        self.multimodal_feature_dim = self.embedding_size
        # MM <<<

        # BI >>>
        self.item_embeddings = nn.Parameter(
            torch.FloatTensor(self.num_item, self.embedding_size))
        init(self.item_embeddings)
        self.multimodal_feature_dim += self.embedding_size
        # BI <<<

        # UI >>>
        self.cf_transformation = nn.Linear(
            self.embedding_size, self.embedding_size)
        init(self.cf_transformation)
        items_in_cf = self.ui_graph.sum(axis=0, dtype=bool)
        self.warm_indices_cf = torch.LongTensor(
            np.argwhere(items_in_cf)[:, 1]).to(device)
        self.cold_indices_cf = torch.LongTensor(
            np.argwhere(~items_in_cf)[:, 1]).to(device)
        self.multimodal_feature_dim += self.embedding_size
        # UI <<<

        # Multimodal Fusion:
        self.w_q = nn.Linear(self.embedding_size,
                             self.embedding_size, bias=False)
        init(self.w_q)
        self.w_k = nn.Linear(self.embedding_size,
                             self.embedding_size, bias=False)
        init(self.w_k)
        self.w_v = nn.Linear(self.embedding_size,
                             self.embedding_size, bias=False)
        init(self.w_v)
        self.ln = nn.LayerNorm(self.embedding_size, elementwise_affine=False)

        # add a learnable end token embedding
        self.end_token = self.num_item  # index of end_token
        self.end_token_embed = nn.Parameter(torch.FloatTensor(1, self.embedding_size))
        nn.init.xavier_uniform_(self.end_token_embed)
        # init(self.end_token_embed)


    def selfAttention(self, features):
        # ipdb.set_trace()

        # features: [bs, #modality, d]
        if "layernorm" in self.attention_components:
            features = self.ln(features)
        q = self.w_q(features)
        k = self.w_k(features)
        if "w_v" in self.attention_components:
            v = self.w_v(features)
        else:
            v = features
        # [bs, #modality, #modality]
        attn = q.mul(self.embedding_size ** -0.5) @ k.transpose(-1, -2)
        attn = attn.softmax(dim=-1)

        features = attn @ v  # [bs, #modality, d]
        # average pooling
        y = features.mean(dim=-2)  # [bs, d]

        return y

    def forward_all(self):
        c_feature = self.c_encoder(self.content_feature)
        t_feature = self.t_encoder(self.text_feature)

        mm_feature_full = F.normalize(c_feature) + F.normalize(t_feature)
        features = [mm_feature_full]
        features.append(self.item_embeddings)

        cf_feature_full = self.cf_transformation(self.cf_feature)
        cf_feature_full[self.cold_indices_cf] = mm_feature_full[self.cold_indices_cf]
        features.append(cf_feature_full)

        features = torch.stack(features, dim=-2)  # [bs, #modality, d]

        # multimodal fusion >>>
        final_feature = self.selfAttention(F.normalize(features, dim=-1))
        # multimodal fusion <<<

        # 加入end
        final_feature = torch.cat([final_feature, self.end_token_embed], dim=0)

        return final_feature

    def forward(self, seq_modify, all=False):
        if all is True:
            return self.forward_all()

        modify_mask = (seq_modify == self.pad) | (seq_modify == self.end_token)
        seq_modify = seq_modify.masked_fill(modify_mask, 0)

        c_feature = self.c_encoder(self.content_feature)
        t_feature = self.t_encoder(self.text_feature)

        mm_feature_full = F.normalize(c_feature) + F.normalize(t_feature)
        mm_feature = mm_feature_full[seq_modify]  # [bs, n_token, d]

        features = [mm_feature]
        bi_feature_full = self.item_embeddings
        bi_feature = bi_feature_full[seq_modify]
        features.append(bi_feature)

        cf_feature_full = self.cf_transformation(self.cf_feature)
        cf_feature_full[self.cold_indices_cf] = mm_feature_full[self.cold_indices_cf]
        cf_feature = cf_feature_full[seq_modify]
        features.append(cf_feature)

        features = torch.stack(features, dim=-2)  # [bs, n_token, #modality, d]
        bs, n_token, N_modal, d = features.shape

        # multimodal fusion >>>
        # ipdb.set_trace()
        final_feature = self.selfAttention(
            F.normalize(features.view(-1, N_modal, d), dim=-1))
        final_feature = final_feature.view(bs, n_token, d)
        # multimodal fusion <<<

        return final_feature

    def generate_two_subs(self, dropout_ratio=0):
        c_feature = self.c_encoder(self.content_feature)
        t_feature = self.t_encoder(self.text_feature)

        # early-fusion
        mm_feature_full = F.normalize(c_feature) + F.normalize(t_feature)
        features = [mm_feature_full]

        features.append(self.item_embeddings)

        cf_feature_full = self.cf_transformation(self.cf_feature)
        cf_feature_full[self.cold_indices_cf] = mm_feature_full[self.cold_indices_cf]
        features.append(cf_feature_full)

        features = torch.stack(features, dim=-2)  # [bs, #modality, d]
        size = features.shape[:2]  # (bs, #modality)

        def random_mask():
            random_tensor = torch.rand(size).to(features.device)
            mask_bool = random_tensor < dropout_ratio  # the remainders are true
            masked_feat = features.masked_fill(mask_bool.unsqueeze(-1), 0)

            # multimodal fusion >>>
            final_feature = self.selfAttention(
                F.normalize(masked_feat, dim=-1))
            # multimodal fusion <<<
            return final_feature

        return random_mask(), random_mask()


class CLHE(nn.Module):
    def __init__(self, conf, raw_graph, features,reward_model):
        super().__init__()
        self.conf = conf
        device = self.conf["device"]
        self.device = device
        self.num_user = self.conf["num_users"]
        self.num_bundle = self.conf["num_bundles"]
        # self.num_item = self.conf["num_items"]
        self.num_item = self.conf["num_items"]
        self.end = self.num_item  # end_token
        self.pad = self.num_item + 1  # pad_token
        self.embedding_size = 64
        self.ui_graph, self.bi_graph_train, self.bi_graph_seen = raw_graph
        self.item_augmentation = self.conf["item_augment"]
        self.end_weight = self.conf["end_weight"]
        self.length_weight = self.conf["length_reward"]

        self.encoder = HierachicalEncoder(conf, raw_graph, features)
        # decoder has the similar structure of the encoder
        self.decoder = HierachicalEncoder(conf, raw_graph, features)

        self.bundle_encode = TransformerEncoder(conf={
            "n_layer": conf["trans_layer"],
            "dim": 64,
            "num_token": 100,
            "device": self.device,
        }, data={"sp_graph": self.bi_graph_seen})

        self.cl_temp = conf['cl_temp']
        self.cl_alpha = conf['cl_alpha']

        self.bundle_cl_temp = conf['bundle_cl_temp']
        self.bundle_cl_alpha = conf['bundle_cl_alpha']
        self.cl_projector = nn.Linear(self.embedding_size, self.embedding_size)
        init(self.cl_projector)
        if self.item_augmentation in ["FD", "MD"]:
            self.dropout_rate = conf["dropout_rate"]
            self.dropout = nn.Dropout(p=self.dropout_rate)
        elif self.item_augmentation in ["FN"]:
            self.noise_weight = conf['noise_weight']

        self.limit_weight = conf["limit_weight"]
        self.align_weight = conf.get("align_weight", 0.5)
        # with torch.no_grad():
        #     # 假设这是 CLHE 获取所有 item embedding 的方法
        #     self.frozen_reward_embs = reward_model.decoder.forward_all().detach()
        # self.reward_model = reward_model


    def evaluate(self, _, batch):
        idx, x, seq_x = batch
        mask = (seq_x == self.pad) | (seq_x == self.end)
        input_seq = seq_x.clone()
        feat_bundle_view = self.encoder(input_seq)

        bundle_feature = self.bundle_encode(feat_bundle_view, mask=mask, is_mean=True)
        feat_retrival_view = self.decoder(
            (idx, x, input_seq, None, None), all=True)

        logits = bundle_feature @ feat_retrival_view.transpose(0, 1)

        return logits

    def generate_bundle(self, _, batch, max_gen_len=10):
        # ipdb.set_trace()
        idx, x, seq_x = batch
        device = seq_x.device
        end_id = self.end
        pad_id = self.pad
        # ipdb.set_trace()

        batch_size, seed_len = seq_x.shape

        max_len = max_gen_len

        bundles = F.pad(seq_x, (0, max_len - seed_len), value=pad_id) if seed_len < max_len else seq_x[:,
                                                                                                 :max_len].clone()

        filled_len = (bundles != pad_id).sum(dim=1)  # 每个样本当前填入的位置
        finished = (bundles == end_id).any(dim=1)  # 哪些样本已经生成结束

        for _ in range(max_len):
            to_add = (~finished) & (filled_len < max_len)
            if not to_add.any():
                break

            logits = self.evaluate(None, (idx, None, bundles))
            # 屏蔽重复物品（仅处理 to_add 中未完成的样本）
            for i in to_add.nonzero(as_tuple=False).squeeze(-1):
                used_items = bundles[i]
                used_items = used_items[(used_items != pad_id) & (used_items != end_id)].unique()
                logits[i, used_items] = float('-inf')
            # logits[:, end_id] = float('-inf')
            # ipdb.set_trace()
            # 选出下一个 item（仅对未完成的样本）
            next_item = logits.argmax(dim=-1)

            next_item = torch.where(to_add, next_item, torch.full_like(next_item, pad_id))

            # 更新 bundles
            update_indices = to_add.nonzero(as_tuple=False).squeeze(-1)
            bundles[update_indices, filled_len[update_indices]] = next_item[update_indices]

            # 更新状态
            newly_finished = next_item == end_id
            filled_len = torch.where(to_add, filled_len + 1, filled_len)
            finished |= newly_finished | (filled_len >= max_len)

            if finished.all():
                break

        bundles_out = []
        for row in bundles.tolist():
            if end_id in row:
                row = row[:row.index(end_id) + 1]
            bundles_out.append(row)

        out_len = max(len(r) for r in bundles_out)
        bundles_pad = [r + [pad_id] * (out_len - len(r)) for r in bundles_out]

        return torch.tensor(bundles_pad, dtype=torch.long, device=device)


    def propagate(self, test=False):
        return None

    def ppl(self, seq_full):
        """
        seq_full: [batch_size, seq_len]，表示完整的 bundle 序列，不包含 end token
        返回：Perplexity（float）
        """
        device = seq_full.device
        mask = (seq_full == self.pad).to(self.device)
        end_token_id = self.encoder.end_token

        # 构造 target（append end token）
        target = seq_full.clone()
        target[mask] = end_token_id
        target = torch.cat([target, torch.full((target.size(0), 1), end_token_id, device=device)], dim=1)
        input_seq = seq_full.clone()  # encoder.forward masks pad/end in-place

        # 得到 token 表征 [bs, seq_len, dim]
        feat_bundle_view = self.encoder(input_seq)
        bundle_feature = self.bundle_encode(feat_bundle_view, mask=mask, force_causal=True)

        feat_retrieval_view = self.decoder.forward_all()  # [num_items+1, dim]

        log_probs = []
        total_tokens = 0

        for t in range(1, input_seq.shape[1] + 1):  # 预测第 t 个 token
            valid_pos = (seq_full[:, t - 1] != self.pad)
            if valid_pos.sum() == 0:
                continue

            step_feature = bundle_feature[:, :t, :].mean(dim=1)
            cur_logits = step_feature @ feat_retrieval_view.T  # [bs, vocab_size]
            log_softmax = F.log_softmax(cur_logits, dim=-1)

            # 取出当前 step 的 target，并加 one-hot
            target_ids = target[:, t][valid_pos]
            log_prob = log_softmax[valid_pos, target_ids]  # [#valid]

            log_probs.append(log_prob)
            total_tokens += valid_pos.sum().item()

        if total_tokens == 0:
            return float('inf'), 0

        total_nll = -torch.cat(log_probs).sum()
        return total_nll.item(), total_tokens

    def forward(self, batch):
        idx, full, seq_full, modify, seq_modify = batch  # full 是 multi-hot，seq_* 是 item ID 序列，modeify是用于bundle-level的数据增强的
        mask = seq_full == self.pad

        # 构造 target 序列：右移一位 + 最后是 end_token
        end_token_id = self.encoder.end_token
        target = seq_full.clone()
        target[mask] = end_token_id  # 把 pad 的位置标记为 end_token
        target = torch.cat([target, torch.full((target.size(0), 1), self.end, device=target.device)], dim=1)

        input_seq = seq_full.clone()  # 输入为 [A, B, C, D]，目标为 [B, C, D, end]

        feat_bundle_view = self.encoder(input_seq)  # [bs, seq_len, dim]
        bundle_feature = self.bundle_encode(feat_bundle_view, mask=mask)  # [bs, n_token, d]

        feat_retrieval_view = self.decoder.forward_all()  # [num_items+1, dim]

        # 自定义 token 权重（给 end_token 更低权重）>>>>>>>>
        weight = torch.ones(feat_retrieval_view.shape[0], device=self.device)
        weight[self.end] = self.end_weight  # 给 end_token 更低权重
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

        step_losses = []
        align_losses = []
        length_loss = torch.tensor(0.0, device=self.device)
        late_end_loss = torch.tensor(0.0, device=self.device)

        # 计算每个样本的真实长度（去掉 pad 和 end_token）
        real_lengths = ((seq_full != self.pad) & (seq_full != self.end)).sum(dim=1)  # [bs]

        for t in range(1, input_seq.shape[1] + 1):
            valid_pos = (seq_full[:, t - 1] != self.pad)  # 只在有效位置计算 loss
            if valid_pos.sum() == 0:
                break
            step_feature = bundle_feature[:, :t, :].mean(dim=1)
            cur_logits = step_feature @ feat_retrieval_view.T
            # 预测item的损失
            step_loss = loss_fn(cur_logits[valid_pos], target[:, t][valid_pos])
            step_losses.append(step_loss)

            # if self.align_weight > 0:
            #     ipdb.set_trace()
            #     target_ids = target[:, t][valid_pos]
            #
            #     target_embs = self.frozen_reward_embs[target_ids]
            #
            #     cos_sim = F.cosine_similarity(step_feature[valid_pos], target_embs, dim=-1)
            #
            #     step_align_loss = (1.0 - cos_sim).mean()
            #     align_losses.append(step_align_loss)

            # end相关的损失
            top1_pred = cur_logits[valid_pos].argmax(dim=-1)  # 预测的 top-1
            early_end_mask = (top1_pred == self.end)
            if early_end_mask.any():
                # 只对 early_end_mask 位置计算 loss
                logits_end = cur_logits[valid_pos][early_end_mask]  # [#early, vocab_size]
                end_logits = logits_end[:, self.end]
                # 取 topk 中的第2大（不是 end）的 logit
                top2 = logits_end.topk(2, dim=-1).values  # shape: [#early, 2]
                runner_up = top2[:, 1]  # 第2大值
                margin = 1.0
                margin_loss = F.relu(end_logits - runner_up + margin)
                # 动态计算提前结束的惩罚权重
                sample_idx = valid_pos.nonzero(as_tuple=False).squeeze(1)[early_end_mask]
                diff = (real_lengths[sample_idx] - t).clamp(min=0).float()  # 仅在 t < real_len 时为正
                penalty_weight = diff * self.length_weight
                if penalty_weight.numel() > 0:
                    length_loss += (penalty_weight * margin_loss).mean()

            # 延迟结束的样本（late end）
            # 为每个样本动态计算 hard_limit

            hard_limits = real_lengths  # 严格要求在真实长度处结束
            unfinished = (top1_pred != self.end)
            unfinished_idx = valid_pos.nonzero(as_tuple=False).squeeze(1)[unfinished]

            if unfinished_idx.numel() > 0:
                over_limit_mask = t >= hard_limits[unfinished_idx]
                if over_limit_mask.any():
                    cur_logits_valid = cur_logits[valid_pos][unfinished][over_limit_mask]
                    end_prob = F.softmax(cur_logits_valid, dim=-1)[:, self.end]
                    penalty_weight = (t - hard_limits[unfinished_idx][over_limit_mask] + 1).float() * self.limit_weight
                    late_loss = (1.0 - end_prob)
                    late_end_loss += (penalty_weight * late_loss).mean()

        loss = sum(step_losses) / len(step_losses)
        align_loss = sum(align_losses) / len(align_losses) if len(align_losses) > 0 else torch.tensor(0.0,
                                                                                                      device=self.device)
        length_loss = length_loss / len(step_losses)
        late_end_loss = late_end_loss / len(step_losses)

        item_loss = torch.tensor(0).to(self.device)
        items_in_batch = torch.argwhere(full.sum(dim=0)).squeeze()
        if self.cl_alpha > 0:
            item_features = self.encoder.forward_all()[items_in_batch]
            if self.item_augmentation == "FD":
                sub1 = self.cl_projector(self.dropout(item_features))
                sub2 = self.cl_projector(self.dropout(item_features))
            elif self.item_augmentation == "FN":
                sub1 = self.cl_projector(self.noise_weight * torch.randn_like(item_features) + item_features)
                sub2 = self.cl_projector(self.noise_weight * torch.randn_like(item_features) + item_features)
            else:
                sub1 = sub2 = self.cl_projector(item_features)
            item_loss = self.cl_alpha * cl_loss_function(sub1, sub2, self.cl_temp)

        # bundle-level 对比学习 loss（可选）
        bundle_loss = torch.tensor(0).to(self.device)
        if self.bundle_cl_alpha > 0:
            feat_bundle_view2 = self.encoder(seq_modify)
            bundle_feature2 = self.bundle_encode(feat_bundle_view2, mask=(seq_modify == self.encoder.pad))
            bundle_loss = self.bundle_cl_alpha * cl_loss_function(
                bundle_feature.view(-1, self.embedding_size),
                bundle_feature2.view(-1, self.embedding_size),
                self.bundle_cl_temp)

        return {
            'loss': loss + item_loss + bundle_loss + length_loss + late_end_loss+ (self.align_weight * align_loss),
            'length_loss': length_loss.detach(),
            'loss_':loss.detach(),
            'late_end_loss': late_end_loss.detach(),
            'item_loss': item_loss.detach(),
            'bundle_loss': bundle_loss.detach(),
            'align_loss': align_loss.detach()
        }
    @torch.no_grad()
    def generate(self, input_items, max_gen_len, temperature=1.0, top_k=None, top_p=None):
        device = input_items[0].device
        end_id = self.end
        pad_id = self.pad

        batch_size, seed_len = input_items.shape
        max_len = max_gen_len

        bundles = F.pad(input_items, (0, max_len - seed_len), value=pad_id) if seed_len < max_len else input_items[:,
                                                                                                       :max_len].clone()
        filled_len = (bundles != pad_id).sum(dim=1)
        finished = (bundles == end_id).any(dim=1)

        for _ in range(max_len):
            to_add = (~finished) & (filled_len < max_len)
            if not to_add.any():
                break

            logits = self.evaluate(None, (None, None, bundles))  # 获取所有 token 的 logits
            logits /= temperature  # 应用温度参数


            # 屏蔽已使用的物品
            for i in to_add.nonzero(as_tuple=False).squeeze(-1):
                used_items = bundles[i]
                used_items = used_items[(used_items != pad_id) & (used_items != end_id)].unique()
                logits[i, used_items] = float('-inf')

            # Top-k filtering
            # if top_k is not None:
            #     values, indices = torch.topk(logits[to_add], top_k, dim=-1)
            #     probs = F.softmax(values, dim=-1)
            #     indices = indices.unsqueeze(1).expand(to_add.sum(), 1, top_k)
            #     logits[to_add] = torch.full_like(logits[to_add], float('-inf'))
            #     logits.scatter_(-1, indices, values)

            # Top-p filtering (stable version using logits)
            logits_subset = logits[to_add]
            if top_p is not None and top_p > 0.0:
                probs = F.softmax(logits_subset, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                remove_mask = cumulative_probs > top_p
                remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                remove_mask[..., 0] = False

                sorted_logits = torch.gather(logits_subset, -1, sorted_indices)
                sorted_logits = sorted_logits.masked_fill(remove_mask, float('-inf'))

                logits_subset = torch.zeros_like(sorted_logits).scatter(
                    -1, sorted_indices, sorted_logits
                )

            dist = Categorical(logits=logits_subset)
            next_item = dist.sample()

            update_indices = to_add.nonzero(as_tuple=False).squeeze(-1)
            bundles[update_indices, filled_len[update_indices]] = next_item

            newly_finished = (next_item == end_id)
            filled_len = torch.where(to_add, filled_len + 1, filled_len)
            finished[update_indices] |= (next_item == end_id)
            finished |= (filled_len >= max_len)

            if finished.all():
                break
        completion_mask = ((bundles != pad_id) & (bundles != end_id))

        return bundles, completion_mask

    def compute_log_probs(self, inputs):
        inputs = inputs
        bundles = inputs['gen_bundles'].clone()
        mask = ~inputs['completion_mask'].clone()
        score_mask = inputs['completion_mask'].clone()
        B, L = bundles.shape
        feat_bundle_view = self.encoder(bundles)  # [bs, n_token, d]
        bundle_feature = self.bundle_encode(feat_bundle_view, mask=mask)
        feat_retrieval_view = self.decoder(None, all=True)

        token_log_probs = torch.zeros(B, L, device=feat_retrieval_view.device)
        for t in range(L):
            if t == 0:
                # 没有前缀，跳过
                continue

            # 本位置需要计分的样本（且该位置有效）
            valid_b = score_mask[:, t]
            if not valid_b.any():
                continue
            prefix_feat = bundle_feature[valid_b, :t, :].mean(dim=1)  # [N, D]
            logits_t = prefix_feat @ feat_retrieval_view.T  # [N, V]
            log_probs_t = F.log_softmax(logits_t, dim=-1)  # [N, V]

            target_ids = bundles[valid_b, t]  # [N]
            token_log_probs[valid_b, t] = log_probs_t.gather(1, target_ids.unsqueeze(1)).squeeze(1)

        return token_log_probs

    def get_bundle_embedding(self, seq_x):
        mask = (seq_x == self.pad) | (seq_x == self.end)
        feat_bundle_view = self.encoder(seq_x)
        bundle_emb = self.bundle_encode(feat_bundle_view, mask=mask, is_mean=True)  # [bs, dim]
        return bundle_emb
