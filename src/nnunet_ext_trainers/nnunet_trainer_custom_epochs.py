"""Official nnU-Net v2 trainer subclass with configurable epoch count."""
import os
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_CustomEpochs(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=None):
        if device is None:
            import torch
            device = torch.device('cuda')
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get('NNUNET_CUSTOM_EPOCHS', '150'))
        if self.num_epochs < 1:
            raise ValueError('NNUNET_CUSTOM_EPOCHS must be a positive integer')
