import tensorflow as tf
from tensorflow.keras import optimizers
from config import EPOCHS_STAGE2
from data_loader import load_data
from model_builder import build_fcnn
from callbacks import make_scheduler

def stage2_search_scheduler(best_arch):
    train_gen, val_gen, _ = load_data()

    layer_sizes, activations, _ = best_arch
    base_lr = 0.03

    schedulers = ["cosine", "step", "exp", "plateau"]
    results = []

    for name in schedulers:        

        model = build_fcnn(
            layer_sizes=layer_sizes,
            activations=activations,
            dropout=0.2,
            l2=5e-5
        )

        model.compile(
            optimizer=optimizers.SGD(base_lr, momentum=0.9),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        cb = make_scheduler(name, base_lr)

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS_STAGE2,
            callbacks=[cb],
            verbose=1
        )

        best_val_acc = max(history.history["val_accuracy"])
        results.append((name, best_val_acc))
        print(f"{name}: BEST val_acc = {best_val_acc:.4f}")

        tf.keras.backend.clear_session()

    best = max(results, key=lambda x: x[1])    
    return best
