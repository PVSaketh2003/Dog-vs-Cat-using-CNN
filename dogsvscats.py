import tensorflow
from tensorflow.keras.preprocessing.image import ImageDataGenerator,load_img, img_to_array
from keras.models import Sequential
from keras.layers import Conv2D,Dense,Flatten,MaxPooling2D
import numpy as np

# data generator
datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_directory(
    r"/Users/pvsairamsaketh/Desktop/cnn/dataset/train",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

val_gen = datagen.flow_from_directory(
    r"/Users/pvsairamsaketh/Desktop/cnn/dataset/validation",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

test_gen = datagen.flow_from_directory(
    r"/Users/pvsairamsaketh/Desktop/cnn/dataset/test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)
# ---- SIMPLE CNN MODEL ----
model = Sequential([
    
    Conv2D(32, (3,3), activation='relu',input_shape=(224,224,3)),
    MaxPooling2D(),
    Flatten(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

# ---- TRAINING ----
model.fit(train_gen, validation_data=val_gen, epochs=5)

# ---- CLASS LABELS ----
labels = train_gen.class_indices
print("Class Labels:", labels)

#evaluate it
loss,acc = model.evaluate(test_gen)
print("accuracy :",acc)
# ---- TEST ENTIRE FOLDER ----
# Load all images from test folder
test_folder = r"/Users/pvsairamsaketh/Desktop/cnn/dataset/test/dogs"  # put folder path

test_data = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test_folder,
    target_size=(224, 224),
    batch_size=1,
    class_mode=None,   # no labels needed
    shuffle=False
)

# Loop and predict
for i in range(len(test_data)):
    img = test_data[i]                           # take image
    pred = model.predict(img)[0][0]              # same approach

    # image file name
    file_name = test_data.filenames[i]

    if pred > 0.5:
        print(file_name, "→ Dog")
    else:
        print(file_name, "→ Cat")
