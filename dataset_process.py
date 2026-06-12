###############################
# 代码描述: 处理数据集
# 作者: Leo
# 创建时间: 2026/06/04 18:25:23
###############################

"""
使用 index 进行数据集划分
有效减少对原本数据集的破坏和复制
对于大占用的数据集有帮助
"""

import os
import glob
import random

VOC_PATH = '/home/leo/self_learning/FCN_learning/FCN/datasets/VOC2012'

voc_path = VOC_PATH
segmentation_clss_path = os.path.join(voc_path, 'Mask')
# 读取 mask 文件的路径。mask 文件是语义分割任务的 label
datasets_index_path = os.path.join(voc_path, 'index')
# 用于存放数据集 index （文件名称）的目录，分为 train.txt val.txt test.txt
os.makedirs(datasets_index_path, exist_ok=True)

mask_files = glob.glob(os.path.join(segmentation_clss_path, '*.png'))
# 获取所有 mask 文件内容


#############################################
# 数据集划分
#############################################

val_ratio = 0.2
test_ratio = 0.1
train_ratio =1 - val_ratio - test_ratio

random.shuffle(mask_files)
# 随机打乱 label 文件顺序

train_files = []
val_files = []
test_files = []
# 初始化 index 列表

train_len = int(len(mask_files)*train_ratio)
val_len = int(len(mask_files)* val_ratio)
# 获取 train val 的长度用于后续分割

train_files = mask_files[:train_len]
val_files = mask_files[train_len:train_len+val_len]
test_files = mask_files[train_len+val_len:]
# 从打乱的 mask files 中通过长度获取各自的 mask 文件


with open(os.path.join(datasets_index_path, 'train.txt'), 'w') as f_train, \
        open(os.path.join(datasets_index_path, 'val.txt'), 'w') as f_val, \
        open(os.path.join(datasets_index_path, 'test.txt'), 'w') as f_test:
    
    for mask_file in train_files:
        file_name = os.path.splitext(os.path.basename(mask_file))[0]
        # 读取文件名，但不包括扩展名(.png)
        f_train.write(f'{file_name}\n')
    
    for mask_file in val_files:
        file_name = os.path.splitext(os.path.basename(mask_file))[0]
        # 读取文件名，但不包括扩展名(.png)
        f_val.write(f'{file_name}\n')

    for mask_file in test_files:
        file_name = os.path.splitext(os.path.basename(mask_file))[0]
        # 读取文件名，但不包括扩展名(.png)
        f_test.write(f'{file_name}\n')