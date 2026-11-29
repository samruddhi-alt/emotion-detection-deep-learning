import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

DATASET = os.getenv('FER2013_CSV', 'data/fer2013/fer2013.csv')
OUTPUT = os.getenv('MODEL_PATH', 'models/emotion_model.h5')

CLASS_NAMES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


def load_fer2013(path):
    import pandas as pd
    frame = pd.read_csv(path)
    pixels = np.array([np.fromstring(row, sep=' ').reshape(48, 48) for row in frame['pixels']], dtype='float32')
    labels = frame['emotion'].values
    pixels = np.expand_dims(pixels / 255.0, axis=-1)
    train_x, val_x, train_y, val_y = train_test_split(pixels, labels, test_size=0.2, stratify=labels, random_state=42)
    return train_x, val_x, tf.keras.utils.to_categorical(train_y, 7), tf.keras.utils.to_categorical(val_y, 7)


def build_model():
    inputs = tf.keras.Input(shape=(48, 48, 1))
    x = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(7, activation='softmax')(x), name='emotion_cnn')


def main():
    if not os.path.exists(DATASET):
        raise FileNotFoundError(f'Dataset not found: {DATASET}. Run scripts/download_data.py first.')

    train_x, val_x, train_y, val_y = load_fer2013(DATASET)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.08),
    ])

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

    os.makedirs(os.path.dirname(OUTPUT) or '.', exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
        tf.keras.callbacks.ModelCheckpoint(OUTPUT, save_best_only=True),
    ]

    augmented = augmentation(tf.convert_to_tensor(train_x), training=True)
    combined_x = np.concatenate([train_x, augmented.numpy()])
    combined_y = np.concatenate([train_y, train_y])

    model.fit(combined_x, combined_y, validation_data=(val_x, val_y), epochs=30, batch_size=64, callbacks=callbacks)
    loss, accuracy = model.evaluate(val_x, val_y, verbose=0)
    print(f'Validation accuracy: {accuracy:.2%}')


if __name__ == '__main__':
    main()
