import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers
from hyperopt import hp, tpe, fmin, Trials, STATUS_OK

from config import EPOCHS_STAGE3, MAX_EVALS, SEED
from data_loader import load_data
from model_builder import build_fcnn
from callbacks import make_scheduler, make_early_stopping

tf.keras.utils.set_random_seed(SEED)

def stage3_hyperopt_search():
    train_gen, val_gen, _ = load_data()

    space = {
        "layer_sizes": hp.choice("layer_sizes", [
            (1024, 512, 256),
            (512, 256, 128),
            (512, 256, 128, 64),
        ]),

        "activations": hp.choice("activations", [
            ("relu", "relu", "relu"),
            ("relu", "relu", "tanh"),
            ("relu", "tanh", "tanh"),
            ("relu", "relu", "tanh", "tanh"),
        ]),

        "dropout": hp.uniform("dropout", 0.0, 0.4),
        "l2": hp.loguniform("l2", np.log(1e-6), np.log(1e-2)),
        "lr": hp.loguniform("lr", np.log(0.003), np.log(0.03)),
        "scheduler": hp.choice("scheduler", ["cosine", "step", "exp", "plateau"]),
    }

    def objective(params):
        if len(params["layer_sizes"]) != len(params["activations"]):
            return {"loss": 1.0, "status": STATUS_OK, **params}

        
        model = build_fcnn(
            params["layer_sizes"],
            params["activations"],
            params["dropout"],
            params["l2"]
        )

        opt = optimizers.SGD(learning_rate=params["lr"], momentum=0.9)
        model.compile(optimizer=opt, loss="categorical_crossentropy",
                      metrics=["accuracy"])

        cb_sched = make_scheduler(params["scheduler"], params["lr"])
        early = make_early_stopping()

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS_STAGE3,
            callbacks=[cb_sched, early],
            verbose=0
        )

        val_acc = max(history.history["val_accuracy"])        

        tf.keras.backend.clear_session()
        return {"loss": 1 - val_acc, "status": STATUS_OK}

    trials = Trials()

    best_indices = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=MAX_EVALS,
        trials=trials
    )

    layer_options = [
        (1024, 512, 256),
        (512, 256, 128),
        (512, 256, 128, 64),
    ]
    act_options = [
        ("relu", "relu", "relu"),
        ("relu", "relu", "tanh"),
        ("relu", "tanh", "tanh"),
        ("relu", "relu", "tanh", "tanh"),
    ]
    sched_options = ["cosine", "step", "exp", "plateau"]

    best_config = {
        "layer_sizes": layer_options[best_indices["layer_sizes"]],
        "activations": act_options[best_indices["activations"]],
        "dropout": best_indices["dropout"],
        "l2": best_indices["l2"],
        "lr": best_indices["lr"],
        "scheduler": sched_options[best_indices["scheduler"]],
    }
        
    return best_config
