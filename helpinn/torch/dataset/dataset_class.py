from helpinn.torch.equations.equation_class import Equation

class Dataset:
    def __init__(
            self,
            eqns: list[Equation]
    ):
        """Class to pass to a trainer.

        Args:
            eqns (list[Equation]):
                list of equations to consider.
                train and validation datasets
                should not be mixed for proper
                ML experience.
        """
        for eqn in eqns:
            assert isinstance(eqn, Equation)

        self.eqns = eqns
        pass

    def __iter__(self):
        return iter(self.eqns)
    
    def update_weights(self, weights: list):
        """Update weights of all stored equations

        Args:
            weights (list):
            list of new weights
            ordered in the same way
            as eqns in the dataset

        """
        eqns = self.eqns
        for eqn, weight in zip(eqns, weights):
            eqn.weight = weight
        pass

    def __getitem__(self, name: str):
        for eqn in self.eqns:
            if name == eqn.name:
                return eqn
        raise KeyError('No equation with such name')
    