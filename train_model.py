import numpy as np
import tensorflow as tf
import kagglehub
import os

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


print("Downloading dataset...")

# Download dataset
path = kagglehub.dataset_download("misrakahmed/vegetable-image-dataset")

print("Dataset Path:", path)


# Dataset paths
train_dir = os.path.join(path, "Vegetable Images", "train")
val_dir = os.path.join(path, "Vegetable Images", "validation")


IMG_SIZE = 224
BATCH_SIZE = 32


# Data Augmentation (Improves Accuracy)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)


# Load Dataset
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)


val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)


print("Building Model...")


# Transfer Learning Model
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)


# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False


# Custom Layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)


model = Model(inputs=base_model.input, outputs=predictions)


# Compile Model
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


print("Training Started...")


# Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

os.makedirs("model", exist_ok=True)

checkpoint = ModelCheckpoint(
    "model/vegetable_model.h5",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)


# Train Model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=3,
    callbacks=[early_stop, checkpoint]
)


# Save Class Names
np.save("class_names.npy", train_generator.class_indices)


print("Model Training Completed Successfully")
print("Model saved in model/vegetable_model.h5")