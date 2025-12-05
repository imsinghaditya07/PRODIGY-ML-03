# Prodigy-ML-03
# Dogs vs Cats Image Classification (SVM)

!pip install opendatasets

import opendatasets as od
import numpy as np
import cv2, os, warnings
from sklearn.model_selection import train_test_split
from sklearn import svm

warnings.filterwarnings("ignore")

# Download dataset
od.download("https://www.kaggle.com/datasets/chetankv/dogs-cats-images?resource=download&select=dataset")

# Paths
train_dir = "dogs-cats-images/dataset/training_set/"
categories = ["cats", "dogs"]

# Load and preprocess data
data = []
for category in categories:
    path = os.path.join(train_dir, category)
    label = categories.index(category)
    for img in os.listdir(path):
        imgpath = os.path.join(path, img)
        img_gray = cv2.imread(imgpath, 0)
        img_resized = cv2.resize(img_gray, (50, 50))
        img_flat = img_resized.flatten()
        data.append([img_flat, label])

# Split into features & labels
features = [d[0] for d in data]
labels   = [d[1] for d in data]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.20, random_state=77
)

# Train SVM model
model = svm.SVC(C=1, kernel='poly', gamma='auto')
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)
