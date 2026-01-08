import cv2
import os

# Path for Haar Cascade file and images directory
haar_file = 'resources/haarcascade_frontalface_default.xml'
datasets = 'images'
sub_data = 'Mayank'  # Change this to the name of the person you're training

# Create a directory for the person if it doesn't exist
path = os.path.join(datasets, sub_data)
if not os.path.isdir(path):
    os.mkdir(path)

# Define image dimensions
(width, height) = (130, 100)

# Initialize Haar Cascade and webcam
face_cascade = cv2.CascadeClassifier(haar_file)
webcam = cv2.VideoCapture(0)

count = 1
while count < 601:
    print(count)
    (_, im) = webcam.read()
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)

    for (x, y, w, h) in faces:
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (width, height))
        cv2.imwrite('%s/%s.png' % (path, count), face_resize)

    count += 1
    cv2.imshow('OpenCV', im)
    key = cv2.waitKey(10)
    if key == 27:
        break

print("Dataset obtained successfully")
webcam.release()
cv2.destroyAllWindows()
