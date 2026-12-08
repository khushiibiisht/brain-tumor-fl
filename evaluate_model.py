
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from torchvision import transforms, datasets
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from model import get_model


# ==========================================
# CONFIGURATION
# ==========================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

TEST_DIR = 'data/Testing'
WEIGHTS_PATH = 'logs/global_weights.npy'
OUTPUT_DIR = 'logs'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f'Using device: {device}')


# ==========================================
# IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# LOAD TEST DATASET
# ==========================================

dataset = datasets.ImageFolder(
    root=TEST_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

classes = dataset.classes

print('\nClasses:', classes)
print('Total test images:', len(dataset))


# ==========================================
# LOAD FEDERATED MODEL
# ==========================================

model = get_model(device)

if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(
        'Global model weights not found!'
    )

weights = np.load(
    WEIGHTS_PATH,
    allow_pickle=True
)

keys = list(model.state_dict().keys())

if len(keys) != len(weights):
    raise ValueError(
        'Model weights do not match model architecture!'
    )

state_dict = {
    key: torch.as_tensor(value)
    for key, value in zip(keys, weights)
}

model.load_state_dict(
    state_dict,
    strict=True
)

model.eval()

print('\nFederated global model loaded successfully!')


# ==========================================
# MODEL PREDICTION
# ==========================================

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = probabilities.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())
        y_prob.extend(probabilities.cpu().numpy())


y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)


# ==========================================
# OVERALL ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print('\n========== OVERALL PERFORMANCE ==========')

print(f'Accuracy: {accuracy * 100:.2f}%')


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print('\n========== CLASSIFICATION REPORT ==========')

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)


# ==========================================
# MACRO AND WEIGHTED METRICS
# ==========================================

print('\n========== MACRO METRICS ==========')

print(
    f"Precision: "
    f"{report['macro avg']['precision'] * 100:.2f}%"
)

print(
    f"Recall: "
    f"{report['macro avg']['recall'] * 100:.2f}%"
)

print(
    f"F1-score: "
    f"{report['macro avg']['f1-score'] * 100:.2f}%"
)

print('\n========== WEIGHTED METRICS ==========')

print(
    f"Precision: "
    f"{report['weighted avg']['precision'] * 100:.2f}%"
)

print(
    f"Recall: "
    f"{report['weighted avg']['recall'] * 100:.2f}%"
)

print(
    f"F1-score: "
    f"{report['weighted avg']['f1-score'] * 100:.2f}%"
)


# ==========================================
# AUC-ROC
# ==========================================

print('\n========== AUC-ROC ==========')

if len(np.unique(y_true)) == len(classes):

    auc = roc_auc_score(
        y_true,
        y_prob,
        multi_class='ovr',
        average='macro',
        labels=list(range(len(classes)))
    )

    print(f'Macro AUC-ROC: {auc:.4f}')

else:
    auc = None
    print(
        'AUC-ROC unavailable: '
        'one or more classes are missing.'
    )


# ==========================================
# CONFUSION MATRIX
# ==========================================

print('\n========== CONFUSION MATRIX ==========')

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)

print(cm)


# ==========================================
# CONFUSION MATRIX VISUALIZATION
# ==========================================

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation='nearest')

plt.title(
    'Confusion Matrix - Federated ResNet-18 (FedAvg)',
    fontsize=13
)

plt.colorbar(
    label='Number of MRI Images'
)

plt.xticks(
    np.arange(len(classes)),
    classes,
    rotation=25,
    ha='right'
)

plt.yticks(
    np.arange(len(classes)),
    classes
)

plt.xlabel('Predicted Class', fontsize=12)
plt.ylabel('Actual Class', fontsize=12)

threshold = cm.max() / 2

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha='center',
            va='center',
            color=(
                'white'
                if cm[i, j] > threshold
                else 'black'
            ),
            fontsize=12
        )

plt.tight_layout()

confusion_path = os.path.join(
    OUTPUT_DIR,
    'confusion_matrix.png'
)

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches='tight'
)

print(
    f'\nConfusion matrix saved to: {confusion_path}'
)

plt.show()
plt.close()


# ==========================================
# SAVE CLASSIFICATION REPORT
# ==========================================

report_path = os.path.join(
    OUTPUT_DIR,
    'classification_report.txt'
)

with open(report_path, 'w') as f:

    f.write('FEDERATED RESNET-18 EVALUATION\n\n')

    f.write(f'Test images: {len(dataset)}\n')
    f.write(f'Accuracy: {accuracy * 100:.2f}%\n')

    f.write(
        f"Macro Precision: "
        f"{report['macro avg']['precision'] * 100:.2f}%\n"
    )

    f.write(
        f"Macro Recall: "
        f"{report['macro avg']['recall'] * 100:.2f}%\n"
    )

    f.write(
        f"Macro F1-score: "
        f"{report['macro avg']['f1-score'] * 100:.2f}%\n"
    )

    if auc is not None:
        f.write(f'Macro AUC-ROC: {auc:.4f}\n')

    f.write('\nCLASSIFICATION REPORT\n')

    f.write(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

    f.write('\nCONFUSION MATRIX\n')
    f.write(np.array2string(cm))


print(
    f'Classification report saved to: {report_path}'
)

print('\n==========================================')
print('EVALUATION COMPLETED SUCCESSFULLY!')
print('==========================================')
