import torch

class Lp_norm:
    """Instances are callable.
    Needed to pass to the Equation
    """
    def __init__(self, p=2, root=False):
        """
        Args:
            p (int, optional): Power of norm. Defaults to 2.
            root (bool, optional): Whether to take p-th root. Defaults to False.
        """
        self.p = p
        self.root = root
        pass

    def __call__(self, x):
        """Returns Lp-average norm without
        taking the p-root by default.

        Args:
            x (torch.tensor): tensor to take norm

        Returns:
            torch.tensor: shape (1,)
        """
        pows = torch.pow(torch.abs(x), self.p)
        norm = torch.mean(pows)
        if self.root:
            norm = torch.pow(norm, 1/self.p)
        return norm
