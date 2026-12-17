import torch
from models.quantization.base_linear import my_hadamard_transform

@torch.no_grad()
@torch.jit.script
def get_ranks(x: torch.Tensor) -> torch.Tensor:
    indices = torch.argsort(x.flatten(), descending=False, stable=True)
    order = torch.zeros_like(indices)
    order[indices] = torch.arange(indices.numel(), device=x.data.device, dtype=order.dtype)
    return order

@torch.no_grad()
@torch.jit.script
def project_to_gaussian(x: torch.Tensor, expected_norm: torch.Tensor) -> torch.Tensor:
    indices = torch.argsort(x.flatten(), descending=False)
    order = torch.zeros_like(indices)
    order[indices] = torch.arange(indices.numel(), device=x.data.device, dtype=order.dtype)
    order = ((order.to(torch.float64) + 0.5) * (2 / order.numel()) - 1)
    approx = (torch.erfinv(order) * (2 ** 0.5)).to(torch.float32)
    approx = approx.view_as(x) * (expected_norm / torch.linalg.norm(approx))
    return approx

@torch.no_grad()
@torch.jit.script
def project_to_laplace(x: torch.Tensor, expected_norm: torch.Tensor) -> torch.Tensor:
    indices = torch.argsort(x.flatten(), descending=False)
    order = torch.zeros_like(indices)
    order[indices] = torch.arange(indices.numel(), device=x.data.device, dtype=order.dtype)
    order = ((order.to(torch.float64) + 0.5) * (2 / order.numel()) - 1)
    approx = (-torch.sign(order) * torch.log1p(-torch.abs(order))).to(torch.float32)
    approx = approx.view_as(x) * (expected_norm / torch.linalg.norm(approx))
    return approx

@torch.no_grad()
@torch.jit.script
def project_to_logistic(x: torch.Tensor, expected_norm: torch.Tensor) -> torch.Tensor:
    indices = torch.argsort(x.flatten(), descending=False)
    order = torch.zeros_like(indices)
    order[indices] = torch.arange(indices.numel(), device=x.data.device, dtype=order.dtype)
    order = ((order.to(torch.float64) + 0.5) * (2 / order.numel()) - 1)
    approx = (torch.log1p(order) - torch.log1p(-order)).to(torch.float32)
    approx = approx.view_as(x) * (expected_norm / torch.linalg.norm(approx))
    return approx

@torch.no_grad()
@torch.jit.script
def project_to_symmetric_uniform(x: torch.Tensor, expected_norm: torch.Tensor) -> torch.Tensor:
    indices = torch.argsort(x.flatten(), descending=False)
    order = torch.zeros_like(indices)
    order[indices] = torch.arange(indices.numel(), device=x.data.device, dtype=order.dtype)
    approx = ((order.to(torch.float64) + 0.5) * (2 / order.numel()) - 1).to(torch.float32)
    approx = approx.view_as(x) * (expected_norm / torch.linalg.norm(approx))
    return approx
