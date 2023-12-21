import cv2
import time
import pyttsx3
import numpy as np
from keras.models import load_model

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

# Dictionary mapping person IDs to their names and presence status
people_dict = {
    0: {"name": "Unknown", "present": False},
    1: {"name": "Lowie", "present": False},
    2: {"name": "Person2", "present": False}
    # Add more people as needed
}

# Parameters for greeting logic
greeting_threshold = 3  # Number of consecutive recognitions needed to trigger a greeting
greeting_counter = {person_id: 0 for person_id in people_dict}
greeted = {person_id: False for person_id in people_dict}
greeting_timeout = 30 * 60  # Timeout in seconds for the greeting

# Parameters for presence detection
presence_timeout = 30 * 60  # Timeout in seconds for considering a person present

while True:
    success, img_original = cap.read()
    faces = facedetect.detectMultiScale(img_original, 1.3, 5)

    for person_id, person_info in people_dict.items():
        detected_person = None

        for x, y, w, h in faces:
            crop_img = img_original[y:y+h, x:x+h]
            img = cv2.resize(crop_img, (224, 224))
            img = img.reshape(1, 224, 224, 3)
            prediction = model.predict(img)
            current_person_id = np.argmax(prediction)
            probability_value = np.amax(prediction)

            # Assuming 0 corresponds to "Unknown"
            if current_person_id == person_id and probability_value > 0.7:  # Adjust this threshold as needed
                detected_person = person_info
                greeting_counter[person_id] += 1

                # If enough consecutive recognitions, trigger greeting
                if greeting_counter[person_id] >= greeting_threshold and not greeted[person_id]:
                    speak(f"Hello, {detected_person['name']}!")
                    greeted[person_id] = True

                    # Set person as present and start presence timer
                    person_info["present"] = True
                    person_info["presence_timer"] = time.time()

        # Check if a person was detected before trying to access its information
        if detected_person is not None:
            cv2.rectangle(img_original, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.rectangle(img_original, (x, y-40), (x+w, y), (0, 255, 0), -2)
            cv2.putText(img_original, detected_person["name"], (x, y-10), font, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img_original, str(round(probability_value*100, 2))+"%", (180, 75), font, 0.75, (255, 0, 0), 2, cv2.LINE_AA)

    # Check for presence timeout
    for person_id, person_info in people_dict.items():
        if person_info["present"] and time.time() - person_info["presence_timer"] > presence_timeout:
            person_info["present"] = False  # Reset presence status if timeout has elapsed
            greeting_counter[person_id] = 0  # Reset the counter
            greeted[person_id] = False  # Reset greeted status

    cv2.imshow("Result", img_original)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
