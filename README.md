# Prodigy ML – Task 3  
## Dogs vs Cats Image Classification using SVM

This project is part of my **Machine Learning Internship at Prodigy InfoTech**.  
In this task, I built a **binary image classification model** to classify **Dogs vs Cats** using **Support Vector Machine (SVM)**.

### Objective
To classify pet images into **Dog** or **Cat** by:
- Loading & preprocessing Kaggle dataset
- Converting images into numeric feature vectors
- Training an **SVM classifier**
- Evaluating the model performance

###  Tech Stack & Libraries Used

| Area | Tools |
|------|-------|
| Programming | Python |
| Image Handling | OpenCV (cv2) |
| Data Source | Kaggle Dataset |
| ML Model | Support Vector Machine (SVM) |
| Dataset Loader | opendatasets |
| Tools | NumPy, Scikit-Learn |

---

### 📂 Dataset  
📌 **Kaggle Dataset:** Dogs vs Cats Images  
🔗 Source: https://www.kaggle.com/datasets/chetankv/dogs-cats-images

The dataset contains:
- **Training Images**
- Two categories: `cats` and `dogs`

---

### 🔧 Model Workflow

```python
# Train SVM model
model = svm.SVC(C=1, kernel='poly', gamma='auto')
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)
