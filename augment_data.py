"""
Ensemble CNN for Colon Cancer Detection using Histopathological Images

Module Description:
-------------------
Script which augments data using histogram equalization and contrast stretching by taking in an image path using:
augment_data(image_path_list)
"""

__author__ = "Akshay Kulkarni"
__version__ = "1.0"
__maintainer__ = "Akshay Kulkarni"
__email__ = "akshaykulkarni3467@gmail.com"

from pathlib import Path
import random
import cv2
import numpy as np

random.seed(45001)


data_path = Path('dataset/')
image_path_list = list(data_path.glob("*/*.jpeg"))

def histogram_equalization(image):
    if len(image.shape) == 3:  
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        raise ValueError("Unsupported image format")

def contrast_stretching(image):
    min_val, max_val = np.min(image), np.max(image)
    stretched = (image - min_val) * (255 / (max_val - min_val))
    return stretched.astype(np.uint8)

def augment_data(image_path_list):
    for i in range(len(image_path_list)):
        name,label = str(image_path_list[i]).split('\\')[-1].split('.')[0],str(image_path_list[i]).split('\\')[-2]
        img = cv2.imread(str(image_path_list[i]))
        hist_img = histogram_equalization(img)
        const_img = contrast_stretching(hist_img)
        rand_num = random.randint(1,10)
        if rand_num <=8:
            try:
                output_dir_train_path = Path(f'preprocessed_data/train/{label}')
                output_dir_train_path.mkdir(parents=True, exist_ok=True)
                save_path = output_dir_train_path / f"{name}.jpeg"
                cv2.imwrite(str(save_path), const_img)
            except:
                print('image not saved {}'.format(name))
        elif rand_num >8 and rand_num<=10:
            try:
                output_dir_test_path = Path(f'preprocessed_data/test/{label}')
                output_dir_test_path.mkdir(parents=True, exist_ok=True)
                save_path = output_dir_test_path / f"{name}.jpeg"
                cv2.imwrite(str(save_path), const_img)
            except:
                print('image not saved {}'.format(name))
                
                
                
if __name__ == '__main__':
    augment_data(image_path_list=image_path_list)