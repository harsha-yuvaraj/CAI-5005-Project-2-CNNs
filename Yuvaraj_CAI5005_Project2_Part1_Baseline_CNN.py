import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Define paths relative to the notebook's location
MODEL_PATH = os.path.join('baseline-vgg-cnn', 'baseline_vgg_cnn_model.keras')
test_dir = 'test'

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load the test dataset
print(f"Loading test data from: {test_dir}")
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    label_mode='int',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_ds.class_names
print(f"Class names: {class_names}")

test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# Load the model
print(f"Loading model from: {MODEL_PATH}")
model = keras.models.load_model(MODEL_PATH)
model.summary()

# Evaluate the model
print("\n--- Model Evaluation on Test Set ---")
loss, accuracy = model.evaluate(test_ds)
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Loss: {loss:.4f}")


# Get predictions
print("\n--- Predictions ---")
# Get true labels
y_true = np.concatenate([y for x, y in test_ds], axis=0)
# Get predicted logits
y_pred_probs = model.predict(test_ds)
# Convert logits to class index (0-9)
y_pred = np.argmax(y_pred_probs, axis=1)

# Classification report
print("\n--- Classification Report ---")
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Confusion matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Baseline Model - Confusion Matrix')
plt.show()