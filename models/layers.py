
import torch
import torch.nn as nn


class CustomDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("p must be in the range [0, 1)")
        self.p = p

    def forward(self, x):
        if self.p == 0 or not self.training:
            return x

        keep_prob = 1.0 - self.p
        random_tensor = torch.rand_like(x)
        binary_mask = (random_tensor < keep_prob).to(x.dtype)

        out = x * binary_mask
        out = out / keep_prob
        return out

    def extra_repr(self):
        return f"p={self.p}"
