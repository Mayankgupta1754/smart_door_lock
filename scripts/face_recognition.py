import cv2
import numpy as np
import os
import serial
import time

# Initialize serial communication with Arduino
arduino = serial.Serial('COM3', 9600)  # Update COM3 with your Arduino port
time.sleep(2)  # Wait for the serial communication to initialize

# Load the trained model and Haar Cascade for face detection
haar_file = 'resources/haarcascade_frontalface_default.xml'
trainer_file = 'trainer.yml'
face_cascade = cv2.CascadeClassifier(haar_file)
model = cv2.face.LBPHFaceRecognizer_create()
model.read(trainer_file)  # Load the pre-trained model

# Load the names corresponding to the labels
datasets = 'images'  # Folder where dataset images are stored
names = []  # List to store names corresponding to the labels

# Populate names list from dataset folder
for subdir in os.listdir(datasets):
    if os.path.isdir(os.path.join(datasets, subdir)):
        names.append(subdir)  # Add the subfolder name as the person's name

# Start the webcam feed
webcam = cv2.VideoCapture(0)

# Door initially locked
arduino.write(b'C')  # Lock the door (Arduino sends 'C' to lock)

# Initialize the timer for keeping the door open
door_open_time = 0
door_open_duration = 5  # Door open for 5 seconds

while True:
    ret, frame = webcam.read()  # Read a frame from the webcam
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)  # Detect faces in the frame

    for (x, y, w, h) in faces:
        # Draw rectangle around detected face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (130, 100))

        # Predict the label (ID) of the detected face
        label, confidence = model.predict(face_resize)

        # If confidence is below a threshold, it's considered a known person
        if confidence < 800:
            name = names[label]  # Get name from the label
            cv2.putText(frame, f'{name} - {confidence:.0f}', (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # Open the door if a known person is detected
            if door_open_time == 0:  # Door is not already open
                print(f"Welcome {name}, opening door...")
                arduino.write(b'O')  # Send signal to open the door (Arduino sends 'O' to open)
                door_open_time = time.time()  # Set the time when the door opened
        else:
            cv2.putText(frame, 'Unknown', (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    # Close the door after the specified open duration
    if door_open_time > 0 and time.time() - door_open_time > door_open_duration:
        print("Closing door...")
        arduino.write(b'C')  # Lock the door (Arduino sends 'C' to lock)
        door_open_time = 0  # Reset the timer

    # Display the frame
    cv2.imshow('Face Recognition', frame)

    # Break the loop if 'Esc' key is pressed
    key = cv2.waitKey(10)
    if key == 27:  # ESC key
        break

# Release the webcam and close the window
webcam.release()
cv2.destroyAllWindows()
