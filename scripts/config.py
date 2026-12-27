import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from utils import train


BASE_DIR = Path(__file__).resolve().parent.parent   # E:\python\proj_4


class TrainConfig:
    DATA_CSV      = str(BASE_DIR / 'dish_enriched.csv')
    IMG_ROOT      = str(BASE_DIR / 'nutrition' / 'data' / 'images')
    OUT_DIR       = str(BASE_DIR / 'runs' / 'exp1')

    SEED          = 42
    IMG_SIZE      = 224
    BATCH_SIZE    = 32
    NUM_WORKERS   = 4

    BACKBONE      = 'resnet18'
    PRETRAINED    = True
    HIDDEN        = 512
    DROPOUT       = 0.3

    EPOCHS        = 20
    PATIENCE      = 10
    TEXT_LR       = 1e-3
    IMAGE_LR      = 1e-4
    CLASSIFIER_LR = 1e-3
    WEIGHT_DECAY  = 1e-4
    AMP           = True
    TTA           = True

    @property
    def ckpt_path(self) -> str:
        return f'{self.OUT_DIR}/best.pt'
    
class Stage3Cfg(TrainConfig):
    DATA_CSV      = str(BASE_DIR / 'dish_enriched.csv')
    IMG_ROOT = str(BASE_DIR / 'nutrition' / 'data' / 'images')
    OUT_DIR       = str(BASE_DIR / 'runs' / 'exp1')

    BATCH_SIZE    = 16         
    EPOCHS        = 20
    PATIENCE      = 8
    SEED          = 42
    AMP           = True
    TTA           = True
    BACKBONE      = 'resnet18'
    TEXT_LR       = 1e-3
    IMAGE_LR      = 1e-4
    CLASSIFIER_LR = 1e-3

if __name__ == '__main__':
    cfg = TrainConfig()
    model, history, test_metrics = train(cfg)
    print('\n=== FINAL TEST ===')
    for k, v in test_metrics.items():
        print(f'{k}: {v:.3f}')