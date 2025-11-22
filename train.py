from model import model  # Import model from model.py
from preprocessing import train_data, valid_data  # Import datasets

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize


history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=20
)


model.save("crop_disease_model.h5")


y_true = valid_data.classes
class_names = list(valid_data.class_indices.keys())


y_pred_prob = model.predict(valid_data)
y_pred = np.argmax(y_pred_prob, axis=1)

cm = confusion_matrix(y_true, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)


plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()


y_true_bin = label_binarize(y_true, classes=range(len(class_names)))

plt.figure(figsize=(7, 6))

for i in range(len(class_names)):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle='--')  # diagonal line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Multiclass)")
plt.legend()
plt.tight_layout()
plt.show()
