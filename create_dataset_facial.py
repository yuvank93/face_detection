#All imports
import cv2
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
import pandas as pd


#code to capture face to create data
model=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
vdo=cv2.VideoCapture(0)
i=1
while True:
    isFrame,frame=vdo.read()
    list_faces=model.detectMultiScale(frame)
    for x,y,w,h in list_faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)
        face=frame[y:y+h,x:x+w]
        cv2.imwrite(f"yuwank_face/{i}.jpg",face)
        i+=1
    cv2.imshow("Face detection",frame)
    key=cv2.waitKey(25)
    if key==ord('q'):
        break
cv2.destroyAllWindows()
vdo.release()
