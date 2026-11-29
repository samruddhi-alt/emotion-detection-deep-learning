import os
import kagglehub

TARGET = os.getenv('FER2013_DATA_DIR', 'data/fer2013')
os.makedirs(TARGET, exist_ok=True)

print('Downloading FER-2013 through KaggleHub...')
path = kagglehub.dataset_download('msambare/fer2013')
print(f'Dataset downloaded to: {path}')
print('Set the dataset directory in scripts/train.py if its CSV layout differs.')
