import torch
import torch.nn as nn
import torch.nn.functional as F
from griffin.utils import select_neurons
from model_kvcache import GPT_KV_Cache, MLP

def get_nanogpt_griffin(model, k_schedule, device): # build an entirely new model
    config = model.config
    for i, l in enumerate(model.transformer.h):
        new_mlp = GriffinMLP(config, k_schedule[i], device) # k_schedule for that layer
        
        # copy the layer properties
        new_mlp.c_proj = l.mlp.c_proj
        new_mlp.c_fc = l.mlp.c_fc
        new_mlp.act_fn = l.mlp.gelu

        assert k_schedule[i] > 0.0
        c_fc_stat = l.mlp.c_proj.weight.data.norm(dim=1) # norm along sequence length axis
        stat = c_fc_stat.unsqueeze(0)
        _, indices = torch.topk(stat, int(stat.shape[1] * new_mlp.k_factor), dim=-1)
        new_mlp.prepare_reduced_weights(indices)
        new_mlp.mag_mask = torch.ones(stat.shape[-1], dtype=bool)
        new_mlp.mag_mask[indices[0]] = False

        l.mlp = new_mlp
    return model


class GriffinMLP(nn.Module):
    def __init__(self, config, k_factor, device):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        self.vocab_size = config.vocab_size
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.bias = config.bias
        self.act_fn = nn.GELU()

        self.k_factor = k_factor
        self.device = device

    def prepare_reduced_weights(self, topk_indices):
        assert topk_indices.shape[0] == 1 # batch size is 1

        self.c_fc_reduced = nn.Linear(self.c_fc.weight.data.shape[1], len(topk_indices), bias=False) # in_features: original in_features; out_features: pruned neurons
        self.c_proj_reduced = nn.Linear(len(topk_indices), self.c_proj.weight.data.shape[0], bias=False).to(self.device) # in_features: pruned neurons from previous layer; out_features: original output neurons
        topk_indices = topk_indices[0]

        self.c_fc_reduced.weight.data = self.c_fc.weight.data[topk_indices]
        self.c_proj_reduced.weight.data = self.c_proj_reduced.weight.data[:, topk_indices].to(self.device) # keep all rows, slice topk_indices columns

    def forward(self, x):
        k_factor = self.k_factor
        if x.shape[1] > 1: # sequence length > 1
            int_states = self.act_fn(self.c_fc(x))

            # expert selection
            if k_factor > 0.0:
                k = int(int_states.shape[-1] * k_factor)
                neuron_stat = ((int_states / int_states.norm(dim=-1).unsqueeze(-1))).norm(dim=1) # norm on last dimension
                topk_weight, topk_indices = select_neurons(neuron_stat, k) # selecting the expert neurons
                self.prepare_reduced_weights(topk_indices) # re-routing to the pruned layers
            c_proj = self.c_proj(int_states)
        else:  # sequence length = 1
            if k_factor == 0.0:  # if totally pruned, skip the entire layer
                c_proj = 0 * x
            else:
                c_proj = self.c_proj_reduced(self.act_fn(self.c_fc_reduced(x))) # follow the already pruned path
        return c_proj