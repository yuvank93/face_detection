{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3f199189-ed80-4eef-88b6-f24c4cf12ef1",
   "metadata": {},
   "outputs": [],
   "source": [
    "#All imports\n",
    "import cv2\n",
    "import os\n",
    "import numpy as np\n",
    "from sklearn.decomposition import PCA\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.model_selection import cross_validate\n",
    "import pandas as pd\n",
    "\n",
    "\n",
    "#code to capture face to create data\n",
    "model=cv2.CascadeClassifier(\"haarcascade_frontalface_default.xml\")\n",
    "vdo=cv2.VideoCapture(0)\n",
    "i=1\n",
    "while True:\n",
    "    isFrame,frame=vdo.read()\n",
    "    list_faces=model.detectMultiScale(frame)\n",
    "    for x,y,w,h in list_faces:\n",
    "        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)\n",
    "        face=frame[y:y+h,x:x+w]\n",
    "        cv2.imwrite(f\"yuwank_face/{i}.jpg\",face)\n",
    "        i+=1\n",
    "    cv2.imshow(\"Face detection\",frame)\n",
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
