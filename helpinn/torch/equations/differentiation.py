import torch
from helpinn.utils.dtypes import *


def hold_dtype(operator):
    """Decorator to handle derivatives of
    complex-valued functions. Pytorch does not
    do it correctly by itself at this version.

    Args:
        operator (callable): some differentiating operator.
    """
    def wrapper(u, *args, **kwargs):
        dtype = u.dtype
        if dtype == torch_float:
            return operator(u, *args, **kwargs)
        elif dtype == torch_complex:
            uR = u.real
            uI = u.imag
            OpR = operator(uR, *args, **kwargs)
            OpI = operator(uI, *args, **kwargs)
            return (OpR + 1j * OpI).type(torch_complex)
        else:
            raise ValueError('Unknown dtype of u')
    return wrapper


@hold_dtype
def laplacian(
    u: torch.tensor,
    x: torch.tensor      
):
    """Generates laplacians of u(x)

    Args:
        u (torch.tensor): function values (n_samples, 1)
        x (torch.tensor): inputs (n_samples, n_dim)

    Returns:
        torch.tensor: (n_samples, 1)
    """
    n_samples = x.shape[0]
    dim = x.shape[1]
    
    L = torch.zeros(
        n_samples, 1, dtype=u.dtype, device=x.device
    )
    
    grad = torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u, device=x.device),
        create_graph=True
    )[0].type(u.dtype)
    for i in range(dim):
        # Extract the i-th component of the gradient
        grad_i = grad[:, i]
        
        # Compute the second derivative
        second_derivative = torch.autograd.grad(
            grad_i,
            x,
            grad_outputs=torch.ones_like(grad_i, device=x.device),
            create_graph=True
        )[0][:, i].type(u.dtype)
        
        # Add the second derivative to the laplacian
        L[:, 0] += second_derivative
    return L


@hold_dtype
def derivative(
        u: torch.tensor,
        x: torch.tensor,
        direction: int
):
    """Takes the first derivative along given axis

    Args:
        u (torch.tensor): function values (n_samples, 1)
        x (torch.tensor): inputs (n_samples, n_dim)
        direction (int): derivative direction axis number (0 to n_dim-1)

    Returns:
        _type_: _description_
    """
    assert direction < x.shape[1]
    device = x.device

    D = torch.autograd.grad(
        u, x, torch.ones_like(u, device=device),
        create_graph=True, retain_graph=True
    )[0]
    return D[:, direction].view(-1, 1)
