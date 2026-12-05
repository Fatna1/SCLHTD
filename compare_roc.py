import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

gt = sio.loadmat('./data/Sandiego2/groundtruth.mat')['gt'].reshape(-1)  # 'gt' for Sandiego2

runs = [('SCLHTD (baseline)', './result/Sandiego2_baseline_filtered.mat'),
        ('SVPA eps=0.05 (ours)', './result/Sandiego2_SVPA_filtered.mat')]

fig, ax = plt.subplots(figsize=(6, 6))
maps = {}
for name, path in runs:
    d = sio.loadmat(path)['result'].reshape(-1)
    fpr, tpr, _ = roc_curve(gt, d)
    a = auc(fpr, tpr)
    print(f'{name}:  AUC(Pd,Pf) = {a:.4f}')
    ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {a:.4f})')
    maps[name] = d.reshape(120, 120)

ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('AVIRIS1 (Sandiego2)'); ax.legend(loc='lower right')
plt.savefig('./result/ROC_comparison.jpg', dpi=600, bbox_inches='tight')
plt.show()



fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for axm, (name, m) in zip(axes, maps.items()):
    axm.imshow(m, cmap='afmhot'); axm.set_title(name); axm.axis('off')
plt.savefig('./result/maps_comparison.jpg', dpi=600, bbox_inches='tight')
plt.show()