import tensorflow as tf
from tensorflow.keras import optimizers
from config import EPOCHS_STAGE1, SEED
from data_loader import load_data
from model_builder import build_fcnn

tf.keras.utils.set_random_seed(SEED)

def stage1_search_architecture():
    train_gen, val_gen, _ = load_data()

    architectures = [
        ((512, 256, 128), ("relu", "relu", "relu")),
        ((512, 256, 128, 64), ("relu", "relu", "tanh", "tanh")),
        ((1024, 512, 256), ("relu", "relu", "tanh")),
        ((1024, 512, 256), ("relu", "tanh", "tanh")),
    ]

    results = []

    for layer_sizes, activations in architectures:
        print("\n== Архитектура:", layer_sizes, activations)

        model = build_fcnn(
            layer_sizes=layer_sizes,
            activations=activations,
            dropout=0.2,
            l2=5e-5
        )

        model.compile(
            optimizer=optimizers.SGD(0.01, momentum=0.9),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS_STAGE1,
            verbose=1
        )

        best_val_acc = max(history.history["val_accuracy"])
        results.append((layer_sizes, activations, best_val_acc))
        print(f"BEST val_acc = {best_val_acc:.4f}")

        tf.keras.backend.clear_session()

    best = max(results, key=lambda x: x[2])
    print("\nЛучший вариант (этап 1):", best)
    return best
