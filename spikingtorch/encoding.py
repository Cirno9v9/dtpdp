import torch
from torch import nn

class PoissonEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor):
        outspike = torch.rand_like(x).le(x).to(x)
        return outspike
    
class FixPoissonEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.reset()
    
    def reset(self):
        self.mem = 0.
    
    def forward(self, x: torch.Tensor):
        self.mem = x + self.mem
        outspike = torch.zeros_like(self.mem)
        outspike[self.mem >= 1.] = 1
        self.mem[self.mem >= 1.] -= 1
        return outspike
    
