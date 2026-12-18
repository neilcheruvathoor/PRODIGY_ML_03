
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from tkinter import Tk,filedialog

Tk().withdraw()

folder=filedialog.askdirectory(title="Select Kaggle Dataset Folder")

X=[]
Y=[]

print("Loading dataset...")

for filename in os.listdir(folder):
    if filename.startswith("cat.") or filename.startswith("dog."):

        path=os.path.join(folder,filename)
        img=cv2.imread(path)

        if img is None:
            continue

        img=cv2.resize(img,(64,64))
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        features=hog(
            gray,
            orientations=9,
            pixels_per_cell=(8,8),
            cells_per_block=(2,2),
            block_norm="L2-Hys"
        )

        X.append(features)

        if filename.startswith("cat."):
            Y.append(0)
        else:
            Y.append(1)

X=np.array(X,dtype=np.float32)
Y=np.array(Y)

print("Total images:",len(X))

print("Splitting dataset...")

X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

print("Training SVM model...")

model=make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf",C=10,gamma="scale")
)

model.fit(X_train,Y_train)

print("Training completed!")

Y_pred=model.predict(X_test)

accuracy=accuracy_score(Y_test,Y_pred)

print("\nModel Accuracy:",round(accuracy*100,2),"%")

print("\nClassification Report:")
print(classification_report(
    Y_test,
    Y_pred,
    target_names=["Cat","Dog"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(Y_test,Y_pred))

joblib.dump(model,"cat_dog_svm.pkl")

print("\nModel saved successfully!")

def predict_image(image_path):

    img=cv2.imread(image_path)

    if img is None:
        print("Unable to load image!")
        return

    resized=cv2.resize(img,(64,64))
    gray=cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY)

    features=hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm="L2-Hys"
    )

    prediction=model.predict([features])[0]

    result="Cat" if prediction==0 else "Dog"

    plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    plt.title("Prediction: "+result)
    plt.axis("off")
    plt.show()

    print("Predicted Animal:",result)

print("\nSelect an image to test the model.")

image_path=filedialog.askopenfilename(
    title="Select Cat or Dog Image",
    filetypes=[("Image Files","*.jpg *.jpeg *.png")]
)

if image_path:
    predict_image(image_path)
