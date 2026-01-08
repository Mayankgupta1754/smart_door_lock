import cv2
import numpy as np
import os

haar_file = 'resources/haarcascade_frontalface_default.xml'
datasets = 'images'
trainer_file = 'trainer.yml'

# Prepare images and labels
images, labels = [], []
label_map = {}  # To store names and their corresponding labels

for subdir, dirs, files in os.walk(datasets):
    label = 0  # Start labeling from 0 for the first person
    for dir_name in dirs:
        label_map[label] = dir_name  # Map the label to the person's name
        subject_path = os.path.join(datasets, dir_name)
        for filename in os.listdir(subject_path):
            img_path = os.path.join(subject_path, filename)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            images.append(image)
            labels.append(label)
        label += 1  # Increment the label for each new person

# Train the model
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images, np.array(labels))

# Save the model
model.save(trainer_file)
print(f"Model saved as {trainer_file}")
