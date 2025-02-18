import torch
from torch import nn
import softadapt

from helpinn.torch.dataset import Dataset
from helpinn.utils.dtypes import *
from helpinn.utils.autodict import AutoDictList

from tqdm import tqdm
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
            model: nn.Module,
            optimizer: torch.optim,
            scheduler: torch.optim.lr_scheduler=None
    ):
        """
        Args:
            model (nn.Module): model to train
            optimizer (torch.optim):
                Can be updated between .fit methods.
                Is storred to preserve moments of optim
                strategies such as Adam.
            scheduler (torch.optim.lr_scheduler):
                Scheduler for changing learning rate.
                E.g. ReduceLROnPlateau
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = model.device
        self.loss_history = {
            'train': AutoDictList(),
            'val': AutoDictList()
        }
        pass
    
    def _train_step(self, train_ds):
        optimizer = self.optimizer
        scheduler = self.scheduler
        model = self.model
        optimizer.zero_grad()

        total_loss_weighted = 0
        total_loss = 0
        for eqn in train_ds:
            loss = eqn(model)
            weight = eqn.weight
            name = eqn.name

            total_loss_weighted += loss * weight
            total_loss += loss.item()

            self.loss_history['train'][name+'_weighted'].append(loss.item() * weight)
            self.loss_history['train'][name].append(loss.item())

        total_loss_weighted.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step(total_loss)

        self.loss_history['train']['total_weighted'].append(total_loss_weighted.item())
        self.loss_history['train']['total'].append(total_loss)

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

    def plot_loss(self):
        """Plot non-weighted loss history.
        NOTE: if some equation with 
        previously unknown name was added to the
        dataset after some amount of training epochs,
        its loss points will start at zero. (BUG)
        If validation process has not been called
        one subplot will be empty (BUG)
        """
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for key, val in self.loss_history['train'].items():
            if 'weighted' in key:
                pass
            else:
                axes[0].plot(val, label=key)
        
        for key, val in self.loss_history['val'].items():
            if 'weighted' in key:
                pass
            else:
                axes[1].plot(val, label=key)

        axes[0].set_title('Train loss')
        axes[1].set_title('Val loss')
        for ax in axes.flatten():
            ax.set_yscale('log')
            ax.legend()

        plt.show()
        pass

    def fit(
            self,
            epochs: int,
            train_ds: Dataset,
            val_ds: Dataset=None,
            val_step: int=np.inf,
            softadapt_object: softadapt=None,
            adapt_step: int=None,
            min_train_loss: float=-np.inf
    ):
        """Iteratively train the model.
        At the end of all epochs
        stores the best model relative
        to non-weighted total train loss.
        If you break the process best model
        may not be recovered.

        Args:
            epochs (int): number of epochs for training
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
        self.best_model_state = None
        pbar = tqdm(range(epochs))
        
        for epoch, _ in enumerate(pbar):
            pbar.set_description(f'Train={train_loss:e}\t Val={val_loss:e}')

            train_step(train_ds)
            train_loss = self.loss_history['train']['total'][-1]
            
            if train_loss < best_train_loss:
                best_train_loss = train_loss
                self.best_model_state = self.model.state_dict()

            if train_loss < min_train_loss:
                print('Reached min train loss')
                break

            if epoch % val_step == 0 and epoch!=0:
                inference(val_ds)
                val_loss = self.loss_history['val']['total'][-1]
            
            if softadapt_object is not None and \
            epoch % adapt_step == 0 and \
                epoch != 0:
                    loss_histories = []
                    for eqn in train_ds:
                        name = eqn.name
                        loss_hist = self.loss_history['train'][name]
                        loss_hist = torch.tensor(loss_hist[-adapt_step:])
                        loss_histories.append(loss_hist)
                    weights = softadapt_object.get_component_weights(
                        *loss_histories, verbose=False
                    )
                    train_ds.update_weights(weights)

        self.model.load_state_dict(self.best_model_state)
        pass