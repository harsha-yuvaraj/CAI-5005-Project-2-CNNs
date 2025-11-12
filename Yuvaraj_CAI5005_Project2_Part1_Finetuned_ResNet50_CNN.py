import tensorflow as tf
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer
)
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
)
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import evaluate


MODEL_SAVE_PATH = "resnet50-finetuned-cnn"
MODEL_CHECKPOINT = "microsoft/resnet-50"

# Load dataset
print("Loading dataset...")
# Only load the test data from the local 'test' folder
data_files = {
    "test": "test/**"
}
test_dataset_raw = load_dataset("imagefolder", data_files=data_files, split="test")

# Get labels and create mapping
labels = test_dataset_raw.features["label"].names
num_labels = len(labels)
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = i
    id2label[i] = label

print(f"Class names found: {labels}")

# Preprocess data
print("Loading image processor...")
processor = AutoImageProcessor.from_pretrained(MODEL_CHECKPOINT)

image_mean = processor.image_mean
image_std = processor.image_std
image_size = processor.size["shortest_edge"]


val_transforms = Compose(
    [
        Resize(image_size),
        CenterCrop(image_size),
        ToTensor(),
        Normalize(mean=image_mean, std=image_std),
    ]
)

def apply_val_transforms(examples):
    examples["pixel_values"] = [
        val_transforms(img.convert("RGB")) for img in examples["image"]
    ]
    return examples


print("Applying transforms to test dataset...")
test_dataset = test_dataset_raw.with_transform(apply_val_transforms)

def collate_fn(examples):
    return {
        'pixel_values': torch.stack([x['pixel_values'] for x in examples]),
        'labels': torch.tensor([x['label'] for x in examples])
    }

# Load fine-tuned model
print(f"Loading fine-tuned model from: {MODEL_SAVE_PATH}")
model = AutoModelForImageClassification.from_pretrained(
    MODEL_SAVE_PATH,
    num_labels=num_labels,
    label2id=label2id,
    id2label=id2label
)

# Load the accuracy metric
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return metric.compute(predictions=predictions, references=eval_pred.label_ids)

# Minimal TrainingArguments needed just for evaluation/prediction
training_args = TrainingArguments(
    output_dir="./eval_output",
    per_device_eval_batch_size=32,
    fp16=True,
    remove_unused_columns=False,
)

# Create the trainer
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=test_dataset,
    data_collator=collate_fn,
    compute_metrics=compute_metrics,
)

# Evaluate model (Accuracy)
print("\n--- Fine-Tuned Model Evaluation on Test Set ---")
eval_results = trainer.evaluate()
print(f"Test Accuracy: {eval_results['eval_accuracy']*100:.2f}%")
print(f"Test Loss: {eval_results['eval_loss']:.4f}")

# Get predictions
predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids

# Classification report
print("\n--- Classification Report ---")
report = classification_report(y_true, y_pred, target_names=labels)
print(report)

# Confusion matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels,
            yticklabels=labels)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Fine-Tuned ResNet-50 - Confusion Matrix')
plt.show()