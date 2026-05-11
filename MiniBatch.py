import os
import cv2
import numpy as np
import pickle
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from collections import Counter

def load_dataset(path):
    labels = []
    X = []
    Y = []
    for root, dirs, files in os.walk(path):
        for dir_name in dirs:
            if dir_name not in labels:
                labels.append(dir_name)
            label_dir = os.path.join(root, dir_name)
            for image_file in os.listdir(label_dir):
                if image_file.lower().endswith(('.jpg', '.png')):
                    img_path = os.path.join(label_dir, image_file)
                    img = cv2.imread(img_path)
                    img = cv2.resize(img, (64, 64))
                    X.append(img)
                    Y.append(dir_name)
    X = np.array(X) / 255.0
    Y_indices = np.array([labels.index(y) for y in Y])
    Y_cat = to_categorical(Y_indices, num_classes=len(labels))

    print("Class distribution:", Counter(Y))
    return X, Y_cat, labels

def build_minibatch_model(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

def train_minibatch_model(dataset_path, result_widget=None):
    X, Y, labels = load_dataset(dataset_path)
    if result_widget:
        result_widget.insert("end", f"Dataset loaded: {len(X)} images, {len(labels)} classes.\n")
        result_widget.see("end")
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    model = build_minibatch_model(len(labels))
    sgd = SGD(learning_rate=0.01, momentum=0.9)
    model.compile(optimizer=sgd, loss='categorical_crossentropy', metrics=['accuracy'])

    checkpoint = ModelCheckpoint('minibatch_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)

    history = model.fit(X_train, Y_train, epochs=50, batch_size=32, validation_data=(X_test, Y_test), callbacks=[checkpoint], verbose=1)

    _, acc = model.evaluate(X_test, Y_test, verbose=0)

    with open('labels_minibatch.pkl', 'wb') as f:
        pickle.dump(labels, f)

    result = f"MiniBatch Model Accuracy: {acc:.4f}"
    if result_widget:
        result_widget.insert("end", result + "\n")
        result_widget.see("end")
    return result

def predict_minibatch(img_path):
    model = load_model('minibatch_model.h5')
    with open('labels_minibatch.pkl', 'rb') as f:
        labels = pickle.load(f)
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Image file not found or cannot be opened.")
    img = cv2.resize(img, (64,64))
    img = img.astype('float32') / 255.0
    img = img.reshape(1, 64, 64, 3)
    prediction = model.predict(img)
    print(f"Prediction Probabilities: {prediction}")
    class_id = np.argmax(prediction[0])
    return labels[class_id]
