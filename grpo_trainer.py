import torch
import copy
import models
from reward import WorldKnowledgeRewards
import ipdb


class GRPOTrainer:
    def __init__(self, model, ref_model, reward_model, conf):
        self.weights = conf['weights']
        self.model = model
        self.reward_model = reward_model
        self.ref_model = ref_model
        self.conf = conf
        self._buffered_inputs = None
        self._step = 0
        self.num_iterations = 4
        self.num_generations = 4
        self.reward = WorldKnowledgeRewards(self.conf, self.reward_model)
        self.max_length = 10
        self.epsilon = 0.2
        self.beta = 0.1

    def old_policy(self):
        return self.num_iterations > 1
    # or self.args.gradient_accumulation_steps % self.args.steps_per_generation != 0

    def prepare_input(self, batch, model):
        self.conf["steps_per_generation"] = 1

        generate_every = self.conf["steps_per_generation"] * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            generation_batch, _ = self.generate_and_score_completions(batch, model)
            self._buffered_inputs = generation_batch  # < this is the change
        inputs = self._buffered_inputs[self._step % self.conf["steps_per_generation"]]
        self._step += 1

        return inputs

    def generate_and_score_completions(self, batch, model, max_length=32):
        device = next(model.parameters()).device
        idx, full, seq_full, modify, seq_modify = batch
        num_generations = self.num_generations

        input_items = seq_full[:, 0].clone().unsqueeze(1)  # (batch_size, 1)
        input_items = input_items.repeat_interleave(num_generations, dim=0)  # (batch_size * num_generations, 1)
        target_items = seq_full.clone().repeat_interleave(num_generations, dim=0)
        gen_bundles, completion_mask = model.generate(input_items, max_length, temperature=1.0, top_k=20, top_p=0.9)
        rewards_dict = self.reward.gen_reward(gen_bundles, completion_mask, target_items, self.weights)
        rewards = rewards_dict['reward']
        # rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
        # rewards = (rewards * self.weights.to(device)).nansum(dim=1)
        mean_rewards = rewards.view(-1, num_generations).mean(dim=1)
        std_rewards = rewards.view(-1, num_generations).std(dim=1)
        mean_rewards = mean_rewards.repeat_interleave(num_generations, dim=0)
        std_rewards = std_rewards.repeat_interleave(num_generations, dim=0)
        advantages = (rewards - mean_rewards) / (std_rewards + 1e-4)
        batch_encoded_inputs = {}

        batch_encoded_inputs.update({
            'input_items':
                input_items,
            'advantages':
                advantages,
            'gen_bundles':
                gen_bundles,
            'completion_mask':
                completion_mask
        })

        with torch.no_grad():
            batch_encoded_inputs['old_per_token_logps'] = (
                self.model.compute_log_probs(batch_encoded_inputs) if self.old_policy() else None)
        return batch_encoded_inputs, rewards_dict

    def grpo_loss(self, inputs):
        device = next(self.model.parameters()).device
        model = self.model
        batch_encoded_inputs, reward_dict = self.generate_and_score_completions(inputs, model, max_length=self.max_length)
        # 使用当前模型计算 completion tokens 的对数概率。
        token_log_probs = model.compute_log_probs(batch_encoded_inputs)

        with torch.no_grad():
            ref_token_log_probs = self.ref_model.compute_log_probs(batch_encoded_inputs)

        old_token_log_probs = (
            token_log_probs.detach() if batch_encoded_inputs['old_per_token_logps'] is None else batch_encoded_inputs['old_per_token_logps'])

        per_token_kl = torch.exp(ref_token_log_probs - token_log_probs) - (ref_token_log_probs - token_log_probs) - 1
        advantages = batch_encoded_inputs['advantages']
        completion_mask = batch_encoded_inputs['completion_mask']
        ratio = torch.exp(token_log_probs - old_token_log_probs)
        clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
        adv_loss_1 = ratio * advantages.unsqueeze(1)
        adv_loss_2 = clipped_ratio * advantages.unsqueeze(1)
        adv_loss = torch.min(adv_loss_1, adv_loss_2)

        per_token_loss = - (adv_loss - self.beta * per_token_kl)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / (completion_mask.sum(dim=1) + 1e-6)).mean()

        return {
            'loss': loss,
            'reward_dict': reward_dict
        }
