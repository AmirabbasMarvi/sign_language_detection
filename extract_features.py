import cv2
import os
import mediapipe as mp
import pickle

mp_hands = mp.solutions.hands
data_dir = "./data"

data = []
label = []

with mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3) as hands:
    for dir_ in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, dir_)
        if not os.path.isdir(folder_path):
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            data_aux = []
            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ تصویر {img_name} خوانده نشد")
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    for i in range(len(hand_landmarks.landmark)):
                    
                     x = hand_landmarks.landmark[i].x
                     y = hand_landmarks.landmark[i].y
                     data_aux.append(x)
                     data_aux.append(y)
                data.append(data_aux)
                label.append(dir_)
f=open('data.pickle','wb')
pickle.dump({'data':data,'label':label},f)
f.close()