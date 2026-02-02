"""
Ensemble CNN for Colon Cancer Detection using Histopathological Images

Module Description:
-------------------
Tests either a random image, or an image path using given probabilites:
counter_to_check(probabilites)
predict(image_path, probabilities)
"""

__author__ = "Akshay Kulkarni"
__version__ = "1.0"
__maintainer__ = "Akshay Kulkarni"
__email__ = "akshaykulkarni3467@gmail.com"

from PIL import Image
from ensemble_model import EnsembledModel
import matplotlib.pyplot as plt
from pathlib import Path
import time
import random

def counter_to_check(probs):
    model = EnsembledModel(probs)
    data_path = Path('preprocessed_data/test')
    image_list = list(data_path.glob('*/*.jpeg'))
    random.shuffle(image_list)
    for i in image_list:
        real_label = str(i).split('\\')[-2]
        img = Image.open(i)
        label_dict = model.forward(img)
        print('--------------------------------')
        print(f'''{{Original label : {real_label}}}''')
        print(label_dict)
        time.sleep(0.5)
        
def predict(image_path,probs):
    model = EnsembledModel(probs)
    img = Image.open(image_path)
    label_dict = model.forward(img)
    print('--------------------------------')
    print(label_dict)
    return label_dict

if __name__ == "__main__":
    counter_to_check([0.1,0.1,0.7,0.1])