# hey

---

exp1

```python
from tensorflow import keras
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

data = pd.read_csv("iris.csv")
display(data.head())
data.info()
print(data.shape)

X = data.drop("species", axis=1)
y = data["species"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

print(encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = keras.Sequential([
    keras.Input(shape=(4,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    validation_split=0.1
)

test_loss, test_acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_acc)

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training", "Validation"])
plt.show()

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()
```

exp2

```python
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Training data:", x_train.shape, y_train.shape)
print("Testing data:", x_test.shape, y_test.shape)

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_train[i], cmap="gray")
    plt.axis("off")

plt.show()

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i], cmap="gray")
    plt.axis("off")

plt.show()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    x_train, y_train,
    epochs=10,
    validation_split=0.1
)

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training", "Validation"])
plt.show()

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()

test_loss, test_acc = model.evaluate(x_test, y_test)

print(f"Test Accuracy: {test_acc:.2%}")

y_pred = np.argmax(model.predict(x_test), axis=1)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="weighted"))
print("Recall:", recall_score(y_test, y_pred, average="weighted"))
print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))

print(classification_report(y_test, y_pred))

dnn_model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

dnn_model.summary()

dnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

dnn_history = dnn_model.fit(
    x_train, y_train,
    epochs=10,
    validation_split=0.1
)

dnn_loss, dnn_acc = dnn_model.evaluate(x_test, y_test)

print(f"ANN Test Accuracy: {test_acc:.2%}")
print(f"DNN Test Accuracy: {dnn_acc:.2%}")

plt.plot(history.history["val_accuracy"], label="ANN")
plt.plot(dnn_history.history["val_accuracy"], label="DNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ANN vs DNN Validation Accuracy")
plt.legend()
plt.show()
```

exp3

```python
from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

(X_train, y_train), (X_test, y_test) = keras.datasets.boston_housing.load_data()

print(X_train.shape)
print(X_test.shape)

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

model = keras.Sequential([
    keras.Input(shape=(13,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1)
])

model.summary()

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae", "mse"]
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=50,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=1000,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

hist = pd.DataFrame(history.history)

print("Total Epochs:", len(hist))
print("Final Validation Loss:", hist["val_loss"].iloc[-1])
print("Final Validation MAE:", hist["val_mae"].iloc[-1])
print("Final Validation MSE:", hist["val_mse"].iloc[-1])

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend(["Training", "Validation"])
plt.ylim(0, 50)
plt.show()

loss, mae, mse = model.evaluate(X_test, y_test)

rmse = np.sqrt(mse)

y_pred = model.predict(X_test).flatten()
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("Total Parameters:", model.count_params())
```

exp4

```python
from tensorflow import keras
import matplotlib.pyplot as plt

def build_cnn(input_shape):
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        keras.layers.Conv2D(8, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(16, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("MNIST Training:", x_train.shape, y_train.shape)
print("MNIST Testing:", x_test.shape, y_test.shape)

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_train[i], cmap="gray")
    plt.axis("off")

plt.show()

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i], cmap="gray")
    plt.axis("off")

plt.show()

x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255

model = build_cnn((28, 28, 1))

history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

mnist_loss, mnist_acc = model.evaluate(x_test, y_test)

model.summary()

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

print("CIFAR Training:", x_train.shape, y_train.shape)
print("CIFAR Testing:", x_test.shape, y_test.shape)

x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

model_cifar = build_cnn((32, 32, 3))

history_cifar = model_cifar.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

cifar_loss, cifar_acc = model_cifar.evaluate(x_test, y_test)

model_cifar.summary()

print("MNIST Loss:", mnist_loss)
print("MNIST Accuracy:", mnist_acc)
print("MNIST Parameters:", model.count_params())

print("CIFAR-10 Loss:", cifar_loss)
print("CIFAR-10 Accuracy:", cifar_acc)
print("CIFAR-10 Parameters:", model_cifar.count_params())
```

exp5

```python
!pip install -q tensorflow-datasets importlib-resources

import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from sklearn.metrics import classification_report, confusion_matrix

(train_raw, val_raw), info = tfds.load(
    "cats_vs_dogs",
    split=["train[:80%]", "train[80%:]"],
    as_supervised=True,
    with_info=True
)

def preprocess_image(image, label):
    image = tf.image.resize(image, (160, 160))
    image = preprocess_input(image)
    return image, tf.cast(label, tf.float32)

train_ds = train_raw.map(
    preprocess_image, num_parallel_calls=tf.data.AUTOTUNE
).shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)

val_ds = val_raw.map(
    preprocess_image, num_parallel_calls=tf.data.AUTOTUNE
).batch(32).prefetch(tf.data.AUTOTUNE)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(160, 160, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

loss, accuracy = model.evaluate(val_ds)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy)

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training", "Validation"])
plt.show()

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()

y_true, y_pred = [], []

for images, labels in val_ds:
    probs = model.predict(images, verbose=0).ravel()
    y_true.extend(labels.numpy().astype(int))
    y_pred.extend((probs >= 0.5).astype(int))

print(classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=["Cat", "Dog"],
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Cat", "Dog"],
    yticklabels=["Cat", "Dog"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

model.save("experiment5_mobilenetv2_baseline.keras")
```

exp6

```python
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 160
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

(train_raw, val_raw), info = tfds.load(
    "cats_vs_dogs",
    split=["train[:80%]", "train[80%:]"],
    as_supervised=True,
    with_info=True
)

def preprocess_image(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, tf.cast(label, tf.float32)

train_ds = (train_raw
    .map(preprocess_image, num_parallel_calls=AUTOTUNE)
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

val_ds = (val_raw
    .map(preprocess_image, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE))

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(160, 160, 3)
)

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
output = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training", "Validation"])
plt.show()

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()

loss, accuracy = model.evaluate(val_ds)

print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy:.2%}")

y_true, y_pred = [], []

for images, labels in val_ds:
    probs = model.predict(images, verbose=0).ravel()
    y_true.extend(labels.numpy().astype(int))
    y_pred.extend((probs >= 0.5).astype(int))

print(classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=["Cat", "Dog"],
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Cat", "Dog"],
    yticklabels=["Cat", "Dog"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
```

exp7

```python
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

X_train, y_train = X_train[:10000], y_train[:10000]
X_test, y_test = X_test[:2000], y_test[:2000]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

rnn_model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.SimpleRNN(32),
    layers.Dense(10, activation="softmax")
])

rnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

rnn_model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=128
)

rnn_loss, rnn_acc = rnn_model.evaluate(X_test, y_test)

print("RNN Test Loss:", rnn_loss)
print(f"RNN Test Accuracy: {rnn_acc:.2%}")

lstm_model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.LSTM(32),
    layers.Dense(10, activation="softmax")
])

lstm_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

lstm_model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=128
)

lstm_loss, lstm_acc = lstm_model.evaluate(X_test, y_test)

print("LSTM Test Loss:", lstm_loss)
print(f"LSTM Test Accuracy: {lstm_acc:.2%}")

comparison = pd.DataFrame({
    "Model": ["Simple RNN", "LSTM"],
    "Test Loss": [rnn_loss, lstm_loss],
    "Test Accuracy (%)": [rnn_acc*100, lstm_acc*100]
})

display(comparison.round(4))

print("Accuracy Difference:",
      round(abs(rnn_acc-lstm_acc)*100, 2))

bars = plt.bar(
    ["Simple RNN", "LSTM"],
    [rnn_acc*100, lstm_acc*100]
)

plt.bar_label(bars, fmt="%.2f%%")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.title("RNN vs LSTM Accuracy")
plt.ylim(0, 105)
plt.show()
```

exp8

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

(x, _), _ = keras.datasets.mnist.load_data()

x = (x.astype("float32") / 127.5) - 1
x = x.reshape(-1, 784)
x = tf.convert_to_tensor(x)

G = keras.Sequential([
    keras.Input(shape=(100,)),
    layers.Dense(256, activation="relu"),
    layers.Dense(784, activation="tanh")
])

D = keras.Sequential([
    keras.Input(shape=(784,)),
    layers.Dense(256, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

D.compile(
    optimizer="adam",
    loss="binary_crossentropy"
)

D.trainable = False

gan = keras.Sequential([G, D])

gan.compile(
    optimizer="adam",
    loss="binary_crossentropy"
)

for epoch in range(10000):
    idx = tf.random.uniform((64,), 0, len(x), dtype=tf.int32)
    real = tf.gather(x, idx)

    noise = tf.random.normal((64, 100))
    fake = G(noise, training=False)

    D.trainable = True
    D.train_on_batch(real, tf.ones((64, 1)))
    D.train_on_batch(fake, tf.zeros((64, 1)))

    D.trainable = False
    gan.train_on_batch(
        tf.random.normal((64, 100)),
        tf.ones((64, 1))
    )

    if (epoch + 1) % 1000 == 0:
        print("Iteration:", epoch + 1)

noise = tf.random.normal((1, 100))
image = G.predict(noise, verbose=0)

plt.figure(figsize=(4, 4))
plt.imshow(
    image[0].reshape(28, 28),
    cmap="gray",
    vmin=-1,
    vmax=1
)
plt.axis("off")
plt.show()
```
