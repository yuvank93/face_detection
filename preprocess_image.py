#Code to preprocess images(creating features)
X=[]
y=[]
files=os.listdir("yuwank_face")
for file in files:
    img=cv2.imread(f"yuwank_face/{file}")
    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img=cv2.resize(img,(150,150))
    img=img.flatten()
    img=img/255
    X.append(img)
    y.append('yuwank_face')
files=os.listdir("other_face")
for file in files:
    img=cv2.imread(f"other_face/{file}")
    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img=cv2.resize(img,(150,150))
    img=img.flatten()
    img=img/255
    X.append(img)
    y.append('other_face')
X=np.array(X)
y=np.array(y)

#reducing feature
pca=PCA(.999)
X_train=pca.fit_transform(X)
#model training
model_2=LogisticRegression()
model_2.fit(X_train,y)


pipe_model=Pipeline([('model',LogisticRegression())])
pipe_model.fit(X_train,y)

joblib.dump(pipe_model,"face_detect_model.pkl")


d=cross_validate(model_2,X_train,pd.Series(y).map({'yuwank_face':0,'other_face':1}),cv=5,return_train_score=True)
print(d['train_score'].mean())
print(d['test_score'].mean())
