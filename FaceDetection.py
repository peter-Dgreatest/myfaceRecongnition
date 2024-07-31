import sys

import cv2
import time

print(str(sys.path[0]))

def dectectFace(imageurl):
    # pip install opencv-python==4.5.2
    video=cv2.VideoCapture(imageurl)

    facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("Trainer.yml")

    name_list = [
        "Value1", "Value2", "Value3", "Value4", "Value5", "Value6", 
        "Value7", "Value8", "Value9", "Value10", "Value11", "Value12", "Value13"
    ]

    shouldgo = False
    foundIndex = -1

    while True:
        ret,frame= video.read()
        if ret != True:
            shouldgo = True
            break
        gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)
        for (x,y,w,h) in faces:
            serial, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf<70:
                foundIndex = serial
        frame=cv2.resize(frame, (640, 480))
    video.release()
    cv2.destroyAllWindows()
    return name_list[foundIndex]
    
