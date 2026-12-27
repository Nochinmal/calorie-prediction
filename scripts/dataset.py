import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def get_transforms(img_size: int = 224, train: bool = True) -> A.Compose:
    if train:
        return A.Compose([
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.75, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def _split_ingredients(s: str):
    """Токенизатор для TF-IDF: 'soy sauce, garlic' -> ['soy sauce', 'garlic']."""
    return s.split(', ')

class DishDataset(Dataset):
    """
    Мультимодальный датасет: изображение + TF-IDF + числовые + target(log1p).
    Путь к фото: <img_root>/<dish_id>/rgb.png
    """
    def __init__(self, df: pd.DataFrame, img_root: str,
                 vectorizer: TfidfVectorizer = None,
                 scaler: StandardScaler = None,
                 transforms: A.Compose = None,
                 fit_text: bool = False,
                 target_col: str = 'total_calories'):
        self.df = df.reset_index(drop=True).copy()
        self.img_root = img_root
        self.transforms = transforms

        # --- текст ---
        texts = self.df['ingredients_text'].fillna('').values
        if fit_text:
            self.vectorizer = TfidfVectorizer(
                tokenizer=_split_ingredients,
                lowercase=False,
                min_df=2, sublinear_tf=True, max_features=2000,
            )
            self.text_feats = self.vectorizer.fit_transform(texts).toarray().astype(np.float32)
        else:
            self.vectorizer = vectorizer
            self.text_feats = (vectorizer.transform(texts).toarray().astype(np.float32)
                               if vectorizer is not None else None)

        # --- числовые ---
        num = pd.DataFrame({
            'log_mass':      np.log1p(self.df['total_mass'].values),
            'n_ingredients': self.df['n_ingredients'].values.astype(float),
            'cal_per_g':     self.df['cal_per_g'].values,
        })
        if fit_text:
            self.scaler = StandardScaler().fit(num)
            self.num_feats = self.scaler.transform(num).astype(np.float32)
        else:
            self.scaler = scaler
            self.num_feats = (scaler.transform(num).astype(np.float32)
                              if scaler is not None else None)

        # --- target ---
        self.targets = (np.log1p(self.df[target_col].values).astype(np.float32)
                        if target_col in self.df.columns else None)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        did = str(self.df.iloc[idx]['dish_id'])
        img_path = os.path.join(self.img_root, did, 'rgb.png')
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        tf = self.transforms or get_transforms(train=False)
        image = tf(image=image)['image']

        item = {
            'image':   image,
            'text':    self.text_feats[idx],
            'numeric': self.num_feats[idx],
        }
        if self.targets is not None:
            item['target'] = self.targets[idx]
        return item


def build_loaders(train_df, val_df, img_root,
                  img_size=224, batch_size=32, num_workers=4):
    tr_ds = DishDataset(train_df, img_root,
                        transforms=get_transforms(img_size, True),
                        fit_text=True)
    va_ds = DishDataset(val_df, img_root,
                        transforms=get_transforms(img_size, False),
                        vectorizer=tr_ds.vectorizer, scaler=tr_ds.scaler,
                        fit_text=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           num_workers=num_workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)
    return tr_loader, va_loader, tr_ds.vectorizer, tr_ds.scaler