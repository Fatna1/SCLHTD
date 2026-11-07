
import numpy as np
from scipy.io import loadmat, savemat
from spectral import principal_components

# Load Sandiego2 hyperspectral image
input_data = loadmat(
    './data/sandiego.mat'
)['data']

input_data = np.float32(input_data)

# Normalize
max1 = np.amax(input_data)
min1 = np.amin(input_data)

input_data = (input_data - min1) / (max1 - min1)

# PCA
pc = principal_components(input_data)

# Retain 99% of variance
pc_3 = pc.reduce(num=3)
firstpca = pc_3.transform(input_data)

print("First PCA shape:", firstpca.shape)

savemat(
    './data/Sandiego2/firstpca.mat',
    {'firstpca': firstpca}
)

# Save
path = './data/Sandiego2/firstpca.mat'

savemat(path, {'firstpca': firstpca})

print("firstpca.mat saved successfully")
