import torch
from torch import nn

from helpinn.torch.dataset import Dataset
from helpinn.utils.dtypes import *
from helpinn.utils.autodict import AutoDictList

from tqdm import tqdm
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science', 'no-latex'])

class Trainer:
    """Class responsible for
    proper training of a model.
    Contains fitting method.
    """
    def __init__(
            self,
            model: nn.Module
    ):
        """
        Args:
            model (nn.Module): model to train
        """
        self.model = model
        self.loss_history = {
            'train': AutoDictList(),
            'val': AutoDictList()
        }
        pass

    def _train_step(self, train_ds, optimizer):
        model = self.model

        # Для L-BFGS используем замыкание
        def closure():
            optimizer.zero_grad()
            total_loss = 0
            total_loss_weighted = 0
            self.buffer_closure = {}
            for eqn in train_ds:
                loss = eqn(model)
                weight = eqn.weight
                name = eqn.name

                total_loss += loss.item()
                total_loss_weighted += weight * loss

                self.buffer_closure[name] = loss.item()
            
            total_loss_weighted.backward()

            self.buffer_closure['total'] = total_loss
            self.buffer_closure['total_weighted'] = total_loss_weighted.item()
            return total_loss_weighted
        
        if isinstance(optimizer, torch.optim.LBFGS):
            optimizer.step(closure)
        else:
            closure()
            optimizer.step()

        for name, loss in self.buffer_closure.items():
            self.loss_history['train'][name].append(loss)
        pass

    def _inference(self, val_ds):
        total_loss_weighted = 0
        total_loss = 0
        model = self.model
        for eqn in val_ds:
            name = eqn.name
            weight = eqn.weight
            loss = eqn(model).item()
            total_loss_weighted += loss * weight
            total_loss += loss

            self.loss_history['val'][name+'_weighted'].append(loss * weight)
            self.loss_history['val'][name].append(loss)

        self.loss_history['val']['total_weighted'].append(total_loss_weighted)
        self.loss_history['val']['total'].append(total_loss)

        pass

    def plot_loss(self, return_axes: bool=False):
        """Plot non-weighted loss history.
        NOTE: if some equation with 
        previously unknown name was added to the
        dataset after some amount of training epochs,
        its loss points will start at zero. (BUG)
        If validation process has not been called
        one subplot will be empty (BUG)
        """
        train_losses = [
            (key, val) for key, val in self.loss_history['train'].items()
            if 'weighted' not in key and len(val) > 0 and 'total' not in key
        ]
        val_losses = [
            (key, val) for key, val in self.loss_history['val'].items()
            if 'weighted' not in key and len(val) > 0 and 'total' not in key
        ]
        has_val = len(val_losses) > 0

        ncols = 2 if has_val else 1
        fig, axes_obj = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
        axes = list(axes_obj) if has_val else [axes_obj]

        for key, val in train_losses:
            axes[0].plot(val, label=key)

        if has_val:
            for key, val in val_losses:
                axes[1].plot(val, label=key)

        axes[0].set_title('Train loss')
        if has_val:
            axes[1].set_title('Val loss')

        for ax in axes:
            ax.set_yscale('log')
            if ax.has_data():
                ax.legend()

        if return_axes:
            return axes_obj
        plt.show()
        pass

    def fit(
            self,
            opt_steps: list[tuple],
            train_ds: Dataset,
            val_ds: Dataset=None,
            val_step: int=np.inf,
            softadapt_object=None,
            min_train_loss: float=-np.inf,
            progress: bool=True,
            base_weights=None,
            before_step=None,
    ):
        """Iteratively train the model.
        At the end of all epochs
        stores the best model relative
        to non-weighted total train loss.
        If you break the process best model
        may not be recovered.

        Args:
            opt_steps (list[tuple]):
                list of (optimizer, num_steps).
                Needed to handle warmaups etc.
                Total mount of epochs is the sum
                of all num_steps.
            train_ds (Dataset): equations to minimize their residuals
            val_ds (Dataset, optional): equations to track. Defaults to None.
            val_step (int, optional): Steps between validations. Defaults to np.inf.
            softadapt_object (softadapt, optional): Strategy for adaptive eqns' re-weighting. Defaults to None.
            adapt_step (int, optional): Steps between re-weightings. Possible values are [2, 5]. Defaults to None.
            min_train_loss (float, optional): Exit the training process if the train loss becomes smaller than this value. Defaults to -np.inf.
        """
        train_step = self._train_step
        inference = self._inference
        train_loss = 1e10
        val_loss = 1e10
        best_train_loss = float('inf')
        train_loss_iter_after_best = 0
        val_loss_iter_after_best = 0
        self.best_model_state = self.model.state_dict()

        for optimizer, epochs in opt_steps:
            pbar = tqdm(range(epochs), leave=False, disable=not progress)
            
            for epoch in pbar:
                pbar.set_description(f'Train={train_loss:e}\t Val={val_loss:e}')

                if before_step is not None:
                    before_step(optimizer)
                train_step(train_ds, optimizer)
                train_loss = self.loss_history['train']['total'][-1]
                train_loss_iter_after_best += 1
                if not np.isfinite(train_loss):
                    raise FloatingPointError('Non-finite training loss')
                
                if train_loss < best_train_loss:
                    best_train_loss = train_loss
                    self.best_model_state = deepcopy(self.model.state_dict())
                    train_loss_iter_after_best = 0
                    val_loss_iter_after_best = 0

                if train_loss < min_train_loss:
                    print('Reached min train loss')
                    break

                if epoch % val_step == 0 and epoch!=0 and val_ds is not None:
                    inference(val_ds)
                    val_loss = self.loss_history['val']['total'][-1]
                    val_loss_iter_after_best += 1
                
                if softadapt_object is not None and \
                epoch % 5 == 0 and epoch != 0:
                        loss_histories = []
                        for eqn in train_ds:
                            name = eqn.name
                            loss_hist = self.loss_history['train'][name]
                            loss_hist = torch.tensor(loss_hist[-5:])
                            loss_histories.append(loss_hist)
                        weights = softadapt_object.get_component_weights(
                            *loss_histories, verbose=False
                        )
                        if base_weights is not None:
                            weights = [base * factor for base, factor in zip(base_weights, weights)]
                        train_ds.update_weights(weights)

            for _ in range(train_loss_iter_after_best):
                for key, val in self.loss_history['train'].items():
                    self.loss_history['train'][key].pop(-1)
            for _ in range(val_loss_iter_after_best):
                for key, val in self.loss_history['val'].items():
                    self.loss_history['val'][key].pop(-1)

            self.model.load_state_dict(self.best_model_state)
        pass
