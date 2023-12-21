import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from keras.models import load_model
import pyttsx3
import time

# Initialize text-to-speech engine
def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# Specify the full paths for the model and cascade classifier
model_path = r'C:\Users\lowie\OneDrive\Desktop\Coding\Face Recognition System\keras_model.h5'
cascade_path = r'C:\Users\lowie\OneDrive\Desktop\Coding\Face Recognition System\haarcascade_frontalface_default.xml'

facedetect = cv2.CascadeClassifier(cascade_path)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
font = cv2.FONT_HERSHEY_COMPLEX

# Load the model using the specified path
model = load_model(model_path)

# Dictionary mapping person IDs to their names and greetings
people_dict = {
    0: {"name": "Unknown", "greeting": "Hello, Unknown!"},
    1: {"name": "Lowie", "greeting": "Hello, Lowie!"},
    2: {"name": "Person2", "greeting": "Hello, Person2!"}
    # Add more people as needed
}

# Parameters for greeting logic
greeting_counter = 0
greeting_threshold = 30
greeted = False
greeting_timer = None
greeting_timeout = 10  # Timeout in seconds for the greeting

# Parameters for absence detection
absent_counter = 0
absent_threshold = 30 * 60 * 10  # 30 frames/second * 60 seconds/minute * 10 minutes

while True:
    success, img_original = cap.read()
    faces = facedetect.detectMultiScale(img_original, 1.3, 5)

    detected_person = None

    if len(faces) == 0:
        absent_counter += 1
    else:
        absent_counter = 0

    if absent_counter >= absent_threshold:
        greeted = False  # Reset the greeting when considered absent

    for x, y, w, h in faces:
        crop_img = img_original[y:y+h, x:x+h]
        img = cv2.resize(crop_img, (224, 224))
        img = img.reshape(1, 224, 224, 3)
        prediction = model.predict(img)
        person_id = np.argmax(prediction)
        probability_value = np.amax(prediction)

        # Assuming 0 corresponds to "Unknown"
        if person_id in people_dict:
            detected_person = people_dict[person_id]
            greeting_counter += 1
            if greeting_counter >= greeting_threshold and not greeted:
                speak(detected_person["greeting"])
                greeted = True
                greeting_timer = time.time()  # Start the timer

        cv2.rectangle(img_original, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.rectangle(img_original, (x, y-40), (x+w, y), (0, 255, 0), -2)
        cv2.putText(img_original, detected_person["name"], (x, y-10), font, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img_original, str(round(probability_value*100, 2))+"%", (180, 75), font, 0.75, (255, 0, 0), 2, cv2.LINE_AA)

    # Check for greeting timeout
    if greeting_timer is not None and time.time() - greeting_timer > greeting_timeout:
        greeted = False  # Reset the greeting if the timeout has elapsed
        greeting_timer = None  # Reset the timer

    cv2.imshow("Result", img_original)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
