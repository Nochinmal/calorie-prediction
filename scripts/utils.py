import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torchmetrics
import timm
from transformers import AutoModel, AutoTokenizer
from functools import partial
from tqdm import tqdm


# ---------------- Модель ----------------
class MultiModalNet(nn.Module):
    """
    Пять обучаемых модулей — все должны быть в оптимизаторе:
    text_encoder, image_encoder, text_projection, image_projection, classifier.
    """
    def __init__(self, backbone='resnet18', pretrained=True,
                 text_dim=2000, num_dim=3, hidden=512, dropout=0.3):
        super().__init__()
        # текстовый энкодер: проекция TF-IDF -> hidden
        self.text_encoder    = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU()
        )
        # image encoder: CNN без головы
        self.image_encoder   = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        img_dim = self.image_encoder.num_features
        # проекции (по заданию — отдельными атрибутами)
        self.text_projection = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU()
        )
        self.image_projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(img_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        # финальный классификатор
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden + num_dim, hidden),
            nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, image, text, numeric):
        t = self.text_projection(self.text_encoder(text))
        i = self.image_projection(self.image_encoder(image))
        x = torch.cat([t, i, numeric], dim=1)
        return self.classifier(x).squeeze(1)


# ---------------- Оптимизатор ----------------
def build_optimizer(model: nn.Module, cfg):
    return AdamW([
        {"params": model.text_encoder.parameters(),    "lr": cfg.TEXT_LR},
        {"params": model.image_encoder.parameters(),   "lr": cfg.IMAGE_LR},
        {"params": model.text_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.image_projection.parameters(),"lr": cfg.CLASSIFIER_LR},
        {"params": model.classifier.parameters(),      "lr": cfg.CLASSIFIER_LR},
    ], weight_decay=cfg.WEIGHT_DECAY)


# ---------------- Метрики ----------------
class CalorieMetrics:
    def __init__(self):
        self.mae  = torchmetrics.MeanAbsoluteError()
        self.rmse = torchmetrics.MeanSquaredError(squared=False)
        self.r2   = torchmetrics.R2Score()

    def update(self, pred_log, target_log):
        pred   = torch.expm1(pred_log)
        target = torch.expm1(target_log)
        self.mae.update(pred, target)
        self.rmse.update(pred, target)
        self.r2.update(pred, target)

    def compute(self):
        return {'MAE':  self.mae.compute().item(),
                'RMSE': self.rmse.compute().item(),
                'R2':   self.r2.compute().item()}

    def reset(self):
        for m in (self.mae, self.rmse, self.r2):
            m.reset()


# ---------------- Циклы ----------------
def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    losses = []
    for batch in tqdm(loader, desc='train', leave=False):
        image = batch['image'].to(device)
        text  = batch['text'].to(device)
        num   = batch['numeric'].to(device)
        y     = batch['target'].to(device)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(image, text, num)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
        else:
            pred_log = model(image, text, num)
            pred_cal = torch.expm1(torch.clamp(pred_log, -10, 20))
            true_cal = torch.expm1(torch.clamp(y,       -10, 20))
            loss = criterion(pred_cal, true_cal)
            loss.backward(); optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device, tta=False):
    model.eval()
    metrics = CalorieMetrics()
    all_preds, all_targets = [], []
    for batch in tqdm(loader, desc='val', leave=False):
        image = batch['image'].to(device)
        text  = batch['text'].to(device)
        num   = batch['numeric'].to(device)
        y     = batch['target'].to(device)

        pred = model(image, text, num)
        if tta:
            pred = 0.5 * (pred + model(torch.flip(image, dims=[3]), text, num))
        metrics.update(pred.cpu(), y.cpu())
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y.cpu().numpy())
    return metrics.compute(), np.concatenate(all_preds), np.concatenate(all_targets)


def train(cfg):
    """Единая функция обучения — принимает конфиг, возвращает метрики и историю."""
    from dataset import build_loaders
    from sklearn.model_selection import GroupShuffleSplit
    import random, json
    from pathlib import Path

    # --- seed ---
    random.seed(cfg.SEED); np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED); torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    Path(cfg.OUT_DIR).mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- данные ---
    df = pd.read_csv(cfg.DATA_CSV)
    train_full = df[df.split == 'train'].reset_index(drop=True)
    test_df    = df[df.split == 'test'].reset_index(drop=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=cfg.SEED)
    tr_idx, va_idx = next(gss.split(train_full, groups=train_full['ingredients_text']))
    tr_df = train_full.iloc[tr_idx].reset_index(drop=True)
    va_df = train_full.iloc[va_idx].reset_index(drop=True)

    tr_loader, va_loader, vec, _ = build_loaders(
        tr_df, va_df, cfg.IMG_ROOT,
        img_size=cfg.IMG_SIZE, batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS)
    _, test_loader, _, _ = build_loaders(
        tr_df, test_df, cfg.IMG_ROOT,
        img_size=cfg.IMG_SIZE, batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS)

    # --- модель ---
    model = MultiModalNet(
        backbone=cfg.BACKBONE, pretrained=cfg.PRETRAINED,
        text_dim=len(vec.get_feature_names_out()), num_dim=3,
        hidden=cfg.HIDDEN, dropout=cfg.DROPOUT,
    ).to(device)
    print('params:', sum(p.numel() for p in model.parameters() if p.requires_grad))

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    criterion = nn.L1Loss()
    amp_scaler = torch.cuda.amp.GradScaler() if cfg.AMP and device.type == 'cuda' else None

    # --- цикл ---
    best_mae, bad, history = float('inf'), 0, []
    ckpt = os.path.join(cfg.OUT_DIR, 'best.pt')
    for ep in range(1, cfg.EPOCHS + 1):
        tr_loss = train_one_epoch(model, tr_loader, optimizer, criterion, device, amp_scaler)
        val_metrics, _, _ = evaluate(model, va_loader, device, tta=False)
        scheduler.step()
        history.append({'epoch': ep, 'train_loss': tr_loss, **val_metrics})
        print(f"ep {ep:02d} | loss {tr_loss:.4f} | MAE {val_metrics['MAE']:.2f} | "
              f"RMSE {val_metrics['RMSE']:.2f} | R2 {val_metrics['R2']:.3f}")
        if val_metrics['MAE'] < best_mae:
            best_mae = val_metrics['MAE']
            torch.save(model.state_dict(), ckpt)
            bad = 0
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                print('Early stopping.'); break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_metrics, _, _ = evaluate(model, test_loader, device, tta=cfg.TTA)

    # --- сохранение ---
    pd.DataFrame(history).to_csv(os.path.join(cfg.OUT_DIR, 'history.csv'), index=False)
    with open(os.path.join(cfg.OUT_DIR, 'test_metrics.json'), 'w') as f:
        json.dump({'cfg': cfg.__dict__, 'test_metrics': test_metrics}, f, indent=2, default=str)

    print('TEST:', test_metrics)
    return model, history, test_metrics