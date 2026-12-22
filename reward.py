from openai import OpenAI
import re
import ipdb
import json
import torch
import random
import models




def score_bundles_with_reward(reward_model, bundles, target):
    target_bundle =  target.clone()
    cos_sim = reward_model.get_bundle_embedding_cos(bundles.clone(), target_bundle)
    return cos_sim

def gen_spotify_message(item_list):
    items_message = []
    for index, item_info in enumerate(item_list):
        artist_name = item_info["artist_name"]
        track_name = item_info["track_name"]
        album_name = item_info["album_name"]
        items_message.append(
            {'type': 'text',
             'text': f"""歌曲{index}的名称为：{track_name}, 艺术家名为：{artist_name}，所在的专辑为{album_name};"""})
    dialog_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""
                        # 角色定位
                        你是资深的**音乐领域专家**擅长从多个维度分析音乐列表的质量和整体感。你的任务是基于提供的一个音乐列表的信息，进行专业评分：

                        # 分析任务
                        请从以下四个维度对这个音乐列表进行打分（每项满分5分，取整数）：                  
                        1. **歌曲风格一致性**
                           - 列表中的歌曲是否风格统一？（如流行、摇滚、电子、古典等）
                           - 是否存在明显冲突或突兀的风格跳跃？

                        2. **情绪/节奏一致性**
                           - 歌曲的情绪基调是否一致？（如欢快、忧郁、激昂）
                           - 节奏变化是否自然？是否存在突兀的快慢切换？

                        3. **完整性与丰富度**
                           - 列表是否构成一个完整的听觉体验？
                           - 是否缺少某些必要的元素（如缺乏高潮段落、过渡不自然）？

                        4. **冗余性检查**
                           - 是否有多首重复主题或相似旋律的歌曲？
                           - 是否有不必要的重复艺术家或专辑？
                           - **注意，如果列表中出现多首风格/情绪完全相同的歌曲，可视为冗余并扣分**

                        # 输入信息矩阵，你会得到一个音乐列表中包含的每一首歌曲的标题、艺术家名、所属专辑名。

                        # 判断流程

                        **歌曲属性对比**
                        - 对于给定的音乐列表中的每首歌曲，结合其标题、艺术家和专辑信息，总结出每首歌的描述。
                        - 可以从以下几个角度进行比较分析：
                          - 音乐风格（pop, rock, jazz, classical 等）
                          - 情绪基调（happy, sad, energetic, relaxing 等）
                          - 节奏特点（fast, slow, upbeat, mellow 等）
                          - 艺术家风格（indie, mainstream, experimental 等）

                        **分析过程**
                        - 在分段式分析中，对于每个分析，结合歌曲的属性给出理由
                        - 在Scores中只给出得分


                        # 输出格式

                        ```json
                        {{
                          "Thought": "分段式分析：\\n1. 风格一致性分析 \\n2. 情绪/节奏一致性分析 \\n3. 完整性与丰富度分析 \\n4. 冗余性检查分析 ",
                          "Scores": {{
                                “风格一致性得分”：0-5,
                                “情绪/节奏一致性得分”：0-5,
                                “完整性与丰富度得分”：0-5,
                                “冗余性检查得分”：0-5
                          }}
                        }}
                        # 输入：音乐列表中包含的歌曲如下："""}
            ]
        }
    ]
    dialog_messages.extend(items_message)

    return dialog_messages


def gen_pog_message(item_list):

    items_message = []
    for index, item_info in enumerate(item_list):
        item_title = item_info["title"]
        item_url = item_info["pic_url"] if "pic_url" in item_info else item_info["pic"]
        if not item_url.startswith("http"):
            item_url = "http:" + item_url
        items_message.append(
            {'type': 'text', 'text': f"""物品{index}的标题为：{item_title}, 对应的图像{{image}}:"""})
        items_message.append({'type': 'image_url', 'image_url': {'url': item_url}})
    dialog_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""
                        # 角色定位
                        你是资深的**电商服装搭配领域专家**擅长从多个维度分析商品捆绑搭配是否合理。你的任务是基于提供的一个捆绑内物品的图像和文本表示，：

                        # 分析任务
                        请从以下四个维度对这个捆绑进行打分（每为项满分5分的整数）：                  
                        1. **语义一致性**
                           - 捆绑内的物品是否风格一致？（如颜色、图案、设计元素）
                           - 是否符合统一的穿搭风格？（如休闲、运动、商务）

                        2. **功能一致性**
                           - 捆绑中的商品是否属于同一季节或场景？
                           - 是否存在冲突的功能（如冬装+夏装配饰）？

                        3. **功能完整性**
                           - 捆绑是否构成一个完整的搭配方案？
                           - 是否缺少关键单品（如只有上衣没有下装）？

                        4. **冗余性检查**
                           - 捆绑中是否存在重复或冲突的商品？
                           - 是否出现不合理的叠加（如两件上衣）？
                           - **注意，一个合理的捆绑中严禁出现两个功能相同的物品，如若出现即可给低分**

                        # 输入信息矩阵，你会得到一个捆绑内所包含的每个物品的图片‘{{image}}’，以及对应的物品的title

                        # 判断流程

                        **商品属性对比**
                        - 对于给定服装搭配捆绑内的若干物品，对于每一个item，它的图像‘{{image}}’中可以观察到的各种属性，结合item的title描述，总结出每个item的描述
                        - 可以从以下几个角度进行item之间属性对比，分析是否是一个合理的捆绑
                        - 颜色、款式、图案、风格
                        - 材质、品牌、设计元素
                        - 功能用途与使用场景

                        **分析过程**
                        - 在分段式分析中，对于每个分析，结合商品的属性给出理由，若果严重不符合可以给0分
                        - 在Scores中只给出得分

                        # 输出格式

                        ```json
                        {{
                          "Thought": "分段式分析：\\n1. 语义一致性分析 \\n2. 功能一致性分析 \\n3. 功能完整性分析 \\n4. 冗余性检查分析 ",
                          "Scores": {{
                                “语义一致性得分”：0-5,
                                “功能一致性得分”：0-5,
                                “功能完整性得分”：0-5,
                                “冗余性检查得分”：0-5
                          }}
                        }}
                        # 输入：捆绑内包含的物品如下："""}
            ]
        }
    ]
    dialog_messages[0]["content"].extend(items_message)

    return dialog_messages


def extract_scores(response: str):
    # 先提取出 ```json ... ``` 包裹的部分
    json_match = re.search(r'```json(.*?)```', response, re.S)
    if json_match:
        json_text = json_match.group(1).strip()
        try:
            data = json.loads(json_text)
            if "Scores" in data:
                scores = list(data["Scores"].values())
                return scores
        except Exception as e:
            print("JSON解析失败:", e)

    # 如果 JSON 解析失败，则退而求其次：只取 Scores 后面的4个数字
    score_match = re.search(r'Scores:\s*{([^}]*)}', response, re.S)
    if score_match:
        nums = re.findall(r'\d+', score_match.group(1))
        return [int(n) for n in nums[:4]]

    return None


class WorldKnowledgeRewards:
    def __init__(self, conf, reward_model):
        self.conf = conf
        self.reward_model = reward_model

        KEY = 'bc83aeabe23642ab21bab85eeafd7943'
        self.client = OpenAI(
            api_key=KEY,
            base_url="https://idealab.alibaba-inc.com/api/openai/v1",
        )
        if self.conf["dataset"] == "spotify" or self.conf["dataset"] == "spotify_sparse":
            self.model_name = "qwen2-72b-instruct"
        else:
            self.model_name = "gpt-4o-0806"

        with open(f'datasets/{self.conf["dataset"]}/item_info.json', 'r', encoding='utf-8') as f:
            self.item_info = json.load(f)

    def run_gpt(self, dialog_messages):
        import traceback
        try_times = 2
        while try_times:
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=dialog_messages,
                )

                return completion.choices[0].message.content
            except:
                traceback.print_exc()
                try_times -= 1

        return None

    def gen_reward_pog(self, gen_bundles):
        # 这里传入生产的多个bundle，例如给了一个seed，可能会生产4个不同的bundle
        rewards = []

        for i, bundle in enumerate(gen_bundles):
            item_list = []
            for item in bundle:
                item_id = int(item.item()) if isinstance(item, torch.Tensor) else int(item)
                item_info = self.item_info[str(item_id)]
                item_list.append(item_info)

            # message = gen_pog_message(item_list)
            # response = self.run_gpt(message)
            # if not response:
            #     reward = None
            # else:
            #     numbers = extract_scores(response)
            #     reward = [int(num) for num in numbers]
            #     if len(reward) != 4:
            #         reward = [None, None, None, None]
            reward = [random.randint(0, 5) for _ in range(4)]
            rewards.append(reward)

        return rewards

    def gen_reward_spotify(self, gen_bundles):
        # 这里传入生产的多个bundle，例如给了一个see的，可能会生产4个不同的bundle
        rewards = []

        for i, bundle in enumerate(gen_bundles):
            item_list = []
            for item in bundle:
                item_id = int(item.item()) if isinstance(item, torch.Tensor) else int(item)
                item_info = self.item_info[str(item_id)]
                item_list.append(item_info)

            message = gen_spotify_message(item_list)
            # response = self.run_gpt(message)
            # if not response:
            #     reward = None
            # else:
            #     numbers = extract_scores(response)
            #     reward = [int(num) for num in numbers]
            #     if len(reward) != 4:
            #         reward = [None, None, None, None]

            reward = [random.randint(0, 5) for _ in range(4)]
            rewards.append(reward)

        return rewards


    def gen_reward_length(self, gen_bundles, completion_mask, target_items):
        pad_id = self.conf["num_items"] + 1
        eps = 1; r_max=1.0; alpha=1.0

        target_len = (target_items != pad_id).sum(dim=1) + 1  # [B]
        gen_len = completion_mask.clone().sum(dim=1)  # [B]
        delta = torch.abs(gen_len - target_len)
        reward = torch.zeros_like(delta, dtype=torch.float)

        # 完全正确 & 接近正确
        close = delta <= eps
        reward[close] = r_max * (1 - delta[close] / (eps + 1e-8))

        # 偏差较大
        far = delta > eps
        reward[far] = -alpha * (delta[far] - eps) / target_len[far].float()

        return reward

    def gen_reward_jaccard(self, gen_bundles, target_items):
        prefix_len = 1
        num_items = self.conf["num_items"]
        end_id = num_items
        pad_id = num_items + 1


        # 确定词表维度：因为 pad_id 是最大的 ID，所以维度设为 pad_id + 1
        # 如果你知道 item ID 范围很大但实际稀疏，这里可能需要注意内存，但一般 item 数量是可控的
        vocab_size = pad_id + 1
        batch_size = gen_bundles.shape[0]
        device = gen_bundles.device

        # 1. 切片去掉 prefix
        gen_seqs = gen_bundles[:, prefix_len:]
        tgt_seqs = target_items[:, prefix_len:]

        # 2. 构建 Multi-hot 矩阵 (相当于 set 操作)
        # 初始化全 0 矩阵
        gen_multi_hot = torch.zeros(batch_size, vocab_size, device=device, dtype=torch.float)
        tgt_multi_hot = torch.zeros(batch_size, vocab_size, device=device, dtype=torch.float)

        # 使用 scatter_ 将出现的 item 位置置为 1
        # 这步操作天然去重：如果不重复是 1，重复多次 scatter 还是 1
        gen_multi_hot.scatter_(1, gen_seqs, 1.0)
        tgt_multi_hot.scatter_(1, tgt_seqs, 1.0)

        # 3. 移除特殊 Token (相当于 - {pad_id} - {end_id})
        # gen 集合移除 pad_id 和 end_id
        gen_multi_hot[:, pad_id] = 0
        gen_multi_hot[:, end_id] = 0

        # tgt 集合仅移除 pad_id (严格遵循你原代码的逻辑)
        tgt_multi_hot[:, pad_id] = 0

        # 4. 计算交集 (Intersection) 和 并集 (Union)
        # 交集：两者对应位置都为 1 (乘积为 1)
        intersection = (gen_multi_hot * tgt_multi_hot).sum(dim=1)

        # 并集：两者任意位置为 1 (和 > 0)
        union = ((gen_multi_hot + tgt_multi_hot) > 0).float().sum(dim=1)

        # 5. 计算 Jaccard 系数
        # 为了避免除以 0，可以加一个极小值 eps，或者使用 mask
        eps = 1e-8
        rewards = intersection / (union + eps)

        # 修正 union 为 0 的情况（原代码逻辑是 append 0.0）
        rewards[union == 0] = 0.0

        return rewards


    def gen_reward(self, gen_bundles, completion_mask, target_items, weights):
        w_model, w_len, w_jac = weights
        # ipdb.set_trace()
        if self.conf["dataset"] == "spotify" or self.conf['dataset'] == "spotify_sparse":
            reward_with_model = score_bundles_with_reward(self.reward_model, gen_bundles, target_items)
            # reward_with_llm = self.gen_reward_spotify(gen_bundles)
            reward_with_len = self.gen_reward_length(gen_bundles, completion_mask, target_items)
            reward_with_jaccard = self.gen_reward_jaccard(gen_bundles, target_items)

            return {
                "reward": (reward_with_jaccard * w_jac + reward_with_model * w_model + reward_with_len * w_len),
                "model": reward_with_model,
                "len": reward_with_len,
                "jaccard": reward_with_jaccard
            }
        else:
            reward_with_model = score_bundles_with_reward(self.reward_model, gen_bundles, target_items)
            # reward_with_llm = self.gen_reward_pog(gen_bundles)
            reward_with_len = self.gen_reward_length(gen_bundles, completion_mask, target_items)
            reward_with_jaccard = self.gen_reward_jaccard(gen_bundles, target_items)

            return {
                "reward": (reward_with_jaccard * w_jac + reward_with_model * w_model + reward_with_len * w_len) ,
                "model": reward_with_model,
                "len": reward_with_len,
                "jaccard": reward_with_jaccard
            }