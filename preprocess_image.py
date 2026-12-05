{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fd6ba750-378f-4756-b0c0-30e8038eef14",
   "metadata": {},
   "outputs": [],
   "source": [
    "#Code to preprocess images(creating features)\n",
    "X=[]\n",
    "y=[]\n",
    "files=os.listdir(\"yuwank_face\")\n",
    "for file in files:\n",
    "    img=cv2.imread(f\"yuwank_face/{file}\")\n",
    "    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)\n",
    "    img=cv2.resize(img,(150,150))\n",
    "    img=img.flatten()\n",
    "    img=img/255\n",
    "    X.append(img)\n",
    "    y.append('yuwank_face')\n",
    "files=os.listdir(\"other_face\")\n",
    "for file in files:\n",
    "    img=cv2.imread(f\"other_face/{file}\")\n",
    "    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)\n",
    "    img=cv2.resize(img,(150,150))\n",
    "    img=img.flatten()\n",
    "    img=img/255\n",
    "    X.append(img)\n",
    "    y.append('other_face')\n",
    "X=np.array(X)\n",
    "y=np.array(y)\n",
    "\n",
    "#reducing feature\n",
    "pca=PCA(.999)\n",
    "X_train=pca.fit_transform(X)\n",
    "#model training\n",
    "model_2=LogisticRegression()\n",
    "model_2.fit(X_train,y)\n",
    "\n",
    "\n",
    "pipe_model=Pipeline([('model',LogisticRegression())])\n",
    "pipe_model.fit(X_train,y)\n",
    "\n",
    "joblib.dump(pipe_model,\"face_detect_model.pkl\")\n",
    "\n",
    "\n",
    "d=cross_validate(model_2,X_train,pd.Series(y).map({'yuwank_face':0,'other_face':1}),cv=5,return_train_score=True)\n",
    "print(d['train_score'].mean())\n",
    "print(d['test_score'].mean())"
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
