"""
Training & Evaluation Loops
Handles training VoiceEmotionNet and FusionNet on extracted features.
"""

import logging
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)

from .models import VoiceEmotionNet, FusionNet, save_model

logger = logging.getLogger(__name__)

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _make_weights_for_balanced_classes(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Compute per-sample weights for imbalanced dataset."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weight_per_class = 1.0 / counts
    weights = weight_per_class[labels]
    return torch.from_numpy(weights).float()


class VoiceTrainer:
    """Trains VoiceEmotionNet on voice features."""

    def __init__(self, input_dim: int = 34, num_classes: int = 7,
                 lr: float = 1e-3, epochs: int = 50, batch_size: int = 64):
        self.model = VoiceEmotionNet(input_dim, num_classes)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.history = {"train_loss": [], "train_acc": [], "val_acc": []}

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray | None = None,
              y_val: np.ndarray | None = None,
              save_path: str = "models/voice_emotion_net.pt"):
        """
        Train the model.

        Args:
            X_train: (N, 34) voice feature vectors
            y_train: (N,) integer labels
            X_val: optional validation features
            y_val: optional validation labels
            save_path: where to save best model
        """
        from tqdm import trange

        # Normalise features (z-score)
        self._mean = X_train.mean(axis=0)
        self._std = X_train.std(axis=0) + 1e-8
        X_train_norm = (X_train - self._mean) / self._std

        # Tensors
        X_t = torch.from_numpy(X_train_norm).float()
        y_t = torch.from_numpy(y_train).long()

        # Class-balanced loss weights
        class_weights = _make_weights_for_balanced_classes(y_train, self.num_classes)
        sampler = torch.utils.data.WeightedRandomSampler(
            class_weights, num_samples=len(class_weights), replacement=True,
        )

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

        # Loss & optimizer
        loss_counts = np.bincount(y_train, minlength=self.num_classes).astype(np.float32)
        loss_weights = 1.0 / np.maximum(loss_counts, 1.0)
        loss_weights = loss_weights / loss_weights.sum() * self.num_classes
        criterion = nn.CrossEntropyLoss(
            weight=torch.from_numpy(loss_weights).float()
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                     weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5,
        )

        best_val_acc = 0.0
        self.model.train()

        logger.info("Training VoiceEmotionNet: %d samples, %d epochs", len(y_train), self.epochs)

        for epoch in trange(self.epochs, desc="Voice Training"):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(batch_y)
                preds = logits.argmax(dim=-1)
                epoch_correct += (preds == batch_y).sum().item()
                epoch_total += len(batch_y)

            avg_loss = epoch_loss / max(epoch_total, 1)
            train_acc = epoch_correct / max(epoch_total, 1)
            self.history["train_loss"].append(avg_loss)
            self.history["train_acc"].append(train_acc)

            # Validation
            val_acc = 0.0
            if X_val is not None and y_val is not None:
                val_acc = self.evaluate(X_val, y_val)
                self.history["val_acc"].append(val_acc)
                scheduler.step(1 - val_acc)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    save_model(self.model, save_path, {
                        "mean": self._mean.tolist(),
                        "std": self._std.tolist(),
                        "best_val_acc": best_val_acc,
                        "epoch": epoch,
                    })

            if (epoch + 1) % 10 == 0:
                logger.info(
                    "  Epoch %3d/%d  loss=%.4f  train_acc=%.3f  val_acc=%.3f",
                    epoch + 1, self.epochs, avg_loss, train_acc, val_acc,
                )

        # Save final if no validation
        if X_val is None:
            save_model(self.model, save_path, {
                "mean": self._mean.tolist(),
                "std": self._std.tolist(),
            })

        logger.info("Voice training complete. Best val_acc=%.3f", best_val_acc)
        return self.history

    def evaluate(self, X: np.ndarray, y: np.ndarray, verbose: bool = False) -> float:
        """Evaluate on a dataset, return accuracy."""
        X_norm = (X - self._mean) / self._std
        X_t = torch.from_numpy(X_norm).float()

        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)
            preds = logits.argmax(dim=-1).numpy()
        self.model.train()

        acc = accuracy_score(y, preds)
        if verbose:
            logger.info("Accuracy: %.3f", acc)
            logger.info("F1 (weighted): %.3f", f1_score(y, preds, average="weighted"))
            logger.info("\n%s", classification_report(
                y, preds, target_names=EMOTION_NAMES, zero_division=0,
            ))
        return acc


class FusionTrainer:
    """Trains FusionNet on concatenated modality features."""

    def __init__(self, num_classes: int = 7, lr: float = 5e-4,
                 epochs: int = 40, batch_size: int = 64):
        self.model = FusionNet(num_classes)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_classes = num_classes

    def train(self, face_feats: np.ndarray, voice_feats: np.ndarray,
              text_feats: np.ndarray, labels: np.ndarray,
              save_path: str = "models/fusion_net.pt"):
        """Train fusion model."""
        from tqdm import trange

        face_t = torch.from_numpy(face_feats).float()
        voice_t = torch.from_numpy(voice_feats).float()
        text_t = torch.from_numpy(text_feats).float()
        labels_t = torch.from_numpy(labels).long()

        # Pseudo congruence labels: 1.0 if all modalities agree on dominant
        face_dom = face_feats.argmax(axis=1)
        voice_dom = voice_feats.argmax(axis=1)
        text_dom = text_feats.argmax(axis=1)
        agree = ((face_dom == voice_dom) & (voice_dom == text_dom)).astype(np.float32)
        congruence_t = torch.from_numpy(agree).float().unsqueeze(1)

        dataset = TensorDataset(face_t, voice_t, text_t, labels_t, congruence_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion_emo = nn.CrossEntropyLoss()
        criterion_cong = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                     weight_decay=1e-4)

        self.model.train()
        logger.info("Training FusionNet: %d samples, %d epochs",
                     len(labels), self.epochs)

        for epoch in trange(self.epochs, desc="Fusion Training"):
            total_loss = 0.0
            for face_b, voice_b, text_b, label_b, cong_b in loader:
                optimizer.zero_grad()
                emo_logits, cong_pred = self.model(face_b, voice_b, text_b)

                loss_emo = criterion_emo(emo_logits, label_b)
                loss_cong = criterion_cong(cong_pred, cong_b)
                loss = loss_emo + 0.3 * loss_cong

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(loader)
                logger.info("  Epoch %3d/%d  loss=%.4f", epoch + 1, self.epochs, avg)

        save_model(self.model, save_path)
        logger.info("Fusion training complete. Model saved to %s", save_path)
