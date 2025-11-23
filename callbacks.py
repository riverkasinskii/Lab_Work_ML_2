import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import LearningRateScheduler, ReduceLROnPlateau, EarlyStopping
from config import EPOCHS_FINAL

def cosine_lr_factory(lr0):
    def schedule(epoch):
        return lr0 * 0.5 * (1 + np.cos(np.pi * epoch / EPOCHS_FINAL))
    return schedule

def step_decay_factory(lr0):
    def schedule(epoch):
        return lr0 * (0.5 ** np.floor(epoch / 5))
    return schedule

def exp_decay_factory(lr0):
    def schedule(epoch):
        return lr0 * np.exp(-0.1 * epoch)
    return schedule


def make_scheduler(name, lr0):
    if name == "cosine":
        return LearningRateScheduler(cosine_lr_factory(lr0))
    if name == "step":
        return LearningRateScheduler(step_decay_factory(lr0))
    if name == "exp":
        return LearningRateScheduler(exp_decay_factory(lr0))
    
    return ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)


class EpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        print(
            f"Epoch {epoch+1:02d} | "
            f"loss={logs['loss']:.4f}, acc={logs['accuracy']:.4f} | "
            f"val_loss={logs['val_loss']:.4f}, val_acc={logs['val_accuracy']:.4f} | "
            f"lr={lr:.6f}"
        )


def make_early_stopping():
    return EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True
    )
