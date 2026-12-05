{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b9a71362-6558-4c10-962f-fdb529a938bf",
   "metadata": {},
   "outputs": [],
   "source": [
    "#testing model\n",
    "model=cv2.CascadeClassifier(\"haarcascade_frontalface_default.xml\")\n",
    "vdo=cv2.VideoCapture(0)\n",
    "while True:\n",
    "    isFrame,frame=vdo.read()\n",
    "    list_faces=model.detectMultiScale(frame)\n",
    "    for x,y,w,h in list_faces:\n",
    "        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)\n",
    "        face=frame[y:y+h,x:x+w]\n",
    "        img=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)\n",
    "        img=cv2.resize(img,(150,150))\n",
    "        img=img.flatten()\n",
    "        img=img/255\n",
    "        img=pca.transform([img])\n",
    "        pred=model_2.predict(img)\n",
    "        cv2.putText(frame,pred[0],(x,y-5),cv2.FONT_HERSHEY_PLAIN,2,(255,255,255),2)\n",
    "    cv2.imshow('Face identification',frame)\n",
    "    key=cv2.waitKey(25)\n",
    "    if key==ord('q'):\n",
    "        break\n",
    "cv2.destroyAllWindows()\n",
    "vdo.release()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.9"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
