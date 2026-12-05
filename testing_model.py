#testing model
model=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
vdo=cv2.VideoCapture(0)
while True:
    isFrame,frame=vdo.read()
    list_faces=model.detectMultiScale(frame)
    for x,y,w,h in list_faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)
        face=frame[y:y+h,x:x+w]
        img=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
        img=cv2.resize(img,(150,150))
        img=img.flatten()
        img=img/255
        img=pca.transform([img])
        pred=model_2.predict(img)
        cv2.putText(frame,pred[0],(x,y-5),cv2.FONT_HERSHEY_PLAIN,2,(255,255,255),2)
    cv2.imshow('Face identification',frame)
    key=cv2.waitKey(25)
    if key==ord('q'):
        break
cv2.destroyAllWindows()
vdo.release()
