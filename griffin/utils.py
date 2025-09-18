import torch 

def select_neurons(neuron_stat, k):
    weight, indices = torch.topk(neuron_stat, k, dim=-1)
    return weight, indices