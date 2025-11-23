from tensorflow.keras import optimizers

from config import EPOCHS_FINAL
from data_loader import load_data
from model_builder import build_fcnn
from callbacks import make_scheduler, make_early_stopping, EpochLogger

def stage4_final_training(best_cfg):
    train_gen, val_gen, test_gen = load_data()

    model = build_fcnn(
        best_cfg["layer_sizes"],
        best_cfg["activations"],
        best_cfg["dropout"],
        best_cfg["l2"]
    )

    opt = optimizers.SGD(best_cfg["lr"], momentum=0.9)
    model.compile(
        optimizer=opt,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    cb_sched = make_scheduler(best_cfg["scheduler"], best_cfg["lr"])
    cb_early = make_early_stopping()
    cb_logger = EpochLogger()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINAL,
        callbacks=[cb_sched, cb_early, cb_logger],
        verbose=1
    )

    test_loss, test_acc = model.evaluate(test_gen)
    print(f"\nFINAL TEST accuracy: {test_acc*100:.2f}%")
    print(f"FINAL TEST loss: {test_loss:.4f}")

    return model, history
