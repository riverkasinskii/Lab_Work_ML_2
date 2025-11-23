from tensorflow.keras import layers, models, regularizers
from config import IMG_SIZE, NUM_CLASSES

def build_fcnn(layer_sizes, activations, dropout, l2):
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = layers.Flatten()(inp)
    reg = regularizers.l2(l2)

    for units, act in zip(layer_sizes, activations):
        x = layers.Dense(units, activation=act, kernel_regularizer=reg)(x)
        x = layers.Dropout(dropout)(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inp, out)
