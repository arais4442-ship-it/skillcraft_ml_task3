import os
import cv2
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pandas as pd

# Paths to the directories
cats_dir = 'test/cats'
dogs_dir = 'test/dogs'

# Function to load images and labels
def load_images_and_labels(cats_dir, dogs_dir):
    images = []
    labels = []
    image_paths = []

    # Load cats
    for filename in os.listdir(cats_dir):
        if filename.endswith('.jpg'):
            img_path = os.path.join(cats_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img.flatten())
                labels.append(0)  # 0 for cat
                image_paths.append(img_path)

    # Load dogs
    for filename in os.listdir(dogs_dir):
        if filename.endswith('.jpg'):
            img_path = os.path.join(dogs_dir, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img.flatten())
                labels.append(1)  # 1 for dog
                image_paths.append(img_path)

    return np.array(images), np.array(labels), image_paths

# Load data
X, y, image_paths = load_images_and_labels(cats_dir, dogs_dir)

# Train SVM
clf = svm.SVC(kernel='linear')
clf.fit(X, y)

# Predict
predictions = clf.predict(X)

# Calculate accuracy
accuracy = accuracy_score(y, predictions)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Display first 20 correctly classified cat images
correct_cat_indices = [i for i, (pred, true) in enumerate(zip(predictions, y)) if pred == 0 and true == 0][:20]
fig, axes = plt.subplots(4, 5, figsize=(15, 12))
axes = axes.ravel()

for j, i in enumerate(correct_cat_indices):
    img = cv2.imread(image_paths[i])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    axes[j].imshow(img)
    true_label = 'Cat' if y[i] == 0 else 'Dog'
    pred_label = 'Cat' if predictions[i] == 0 else 'Dog'
    axes[j].set_title(f'True: {true_label}, Pred: {pred_label}')
    axes[j].axis('off')

plt.tight_layout()
plt.show()

# Save predictions to CSV
df = pd.DataFrame({
    'image_path': image_paths,
    'true_label': ['Cat' if label == 0 else 'Dog' for label in y],
    'predicted_label': ['Cat' if pred == 0 else 'Dog' for pred in predictions]
})
df.to_csv('predictions.csv', index=False)
print('Predictions saved to predictions.csv')
