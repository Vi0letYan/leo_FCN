###############################
# 代码描述: 自定义 VOC 数据类
# 作者: Leo
# 创建时间: 2026/06/04 23:16:23
###############################

import os

import torch
import torch.utils.data as data
# torch 标准训练数据的库，用于父类继承
from PIL import Image
# 图像处理库
import numpy as np



#############################################
# 辅助函数
#############################################

def batch_padding(batch, fill_value=0, center=False):
    '''
    统一 batch 中的尺寸大小
    以最大的 img 为标准，放大较小的 img，不缩放而进行填充

    Args:
        batch: 需要被 batch 的一批 imgs 或 masks
        fill_value: padding 处的像素值，img 填充 0 从而不影响输入，mask 填充 255 会在后续直接被忽略。本质是像素值，但是可以根据需求进行修改，如 label 类别序号等
    Return:
        new_batch: 尺寸大小处理一致的 batch
    '''

    max_size = tuple(max(s) for s in zip(*[img.shape for img in batch]))
    # 获得 batch 中每个样本的信息并取最大值，(C, H, W)
    batch_shape = (len(batch),) + max_size
    # 在维度最前方增加 batch_size

    new_batch = batch[0].new(*batch_shape).fill_(fill_value)
    '''将 fill_value 填充整个 h, w 内，作为基础样本
    * 将 batch_shape 解包为 batch_size, C, H, W 四个独立的元素传入 new()'''

    for x, pad_x in zip(batch, new_batch):
        if center:
            # 中心保持不变，四周填充
            offset_h = (pad_x.shape[-2] - x.shape[-2]) // 2
            offset_w = (pad_x.shape[-1] - x.shape[-1]) // 2
            pad_x[..., offset_h:offset_h+x.shape[-2], offset_w:offset_w+x.shape[-1]].copy_(x)
            '''... 表示选中前置所有的维度
            offset_h:offset_h+x.shape[-2] 表示倒数第二维度 H 中，将 x 中的 offset_h:offset_h+x.shape[-2] 的像素值复制给 pad_x'''
        else:
            # 原 img 对齐左上角，其他部分填充
            pad_x[..., :x.shape[-2], :x.shape[-1]].copy_(x)
    
    return new_batch



#############################################
# 自定义数据类
#############################################

class VOCData(data.Dataset):
    def __init__(self, data_path, txt_name,
                 transforms=None):
        '''
        Args:
            data_path: img 原始图像和 mask 语义分割标签文件的父文件夹路径
            txt_name: 要构建的数据集的目标名称，eg: train.txt val.txt test.txt
        '''
        super(VOCData, self).__init__()

        imgs_path = os.path.join(data_path, 'JPEGImages')
        masks_path = os.path.join(data_path, 'Mask')
        # 获得 img 原始图像和 mask 语义分割标签文件路径

        txt_path = os.path.join(data_path, 'index', txt_name)
        # 获得具体需要读取的数据集名称列表文件
        assert os.path.exists(txt_path), "file '{}' does not exist".format(txt_path)

        self.data_index = []
        with open(os.path.join(txt_path), 'r') as f:
            self.data_index = [x.strip() for x in f.readlines() if len(x.strip())>0]
            # f.readlines() 读取所有行后返回一个列表，x.strip() 去除首尾空白符
        
        self.imgs = []
        self.masks = []
        for x in self.data_index:
            self.imgs.append(os.path.join(imgs_path, x + '.jpg'))
            self.masks.append(os.path.join(masks_path, x + '.png'))
        # 为 input 和 label 添加扩展名

        assert (len(self.imgs) == len(self.masks)), 'datasets 数据 label 数量不对应'

        self.transforms = transforms
        # 保存图像预处理与转换


    #############################################
    # VOCData 继承了 PyTorch 的 data.Dataset
    # 而 Dataset 要求子类必须实现 __getitem__ 和 __len__ 两个方法
    # 这样 PyTorch 的 DataLoader 才能通过索引逐个获取样本来构建 batch
    #############################################

    def __getitem__(self, index):
        '''
        python 的魔法函数，用于可以读取 dataset 中的一个样本（图像 + 标签）

        dataset = VOCData("path/to/voc")
        img, target = dataset[0]  # 实际调用的是 dataset.__getitem__(0)

        Args:
            index: 索引
        Return:
            tuple: 原始输入图像 + 语义分割标签
        '''
        
        img = Image.open(self.imgs[index]).convert('RGB')
        # 以 RGB 的格式打开 self.imgs[index]
        mask = Image.open(self.masks[index])
        # 打开 self.masks[index]

        
        if self.transforms is not None:
            # 如果传入了图像预处理方式，就进行数据增强
            img, mask = self.transforms(img, mask)
        else:
            # PIL Image -> numpy -> tensor
            img = torch.as_tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255.0
            # (H, W, 3) -> (3, H, W)，归一化到 [0, 1]
            mask = torch.as_tensor(np.array(mask), dtype=torch.long)
            # mask 是单通道，shape 为 (H, W)，不需要 permute，保持整数类型用于计算损失

        return img, mask

    
    def __len__(self):
        return len(self.imgs)
    

    @staticmethod
    def collate_fn(batch):
        '''
        用于合并一个 batch 的样本
        将 img mask 对拆分为 imgs 一起，masks 一起

        Args:
            batch: 从数据集中获取的样本列表，其中为 (img, mask) 对

        Return:
            (batched_imgs, batched_masks): 被打包好的 batch
        '''

        imgs, masks = list(zip(*batch))
        '''batch 若为 [(img1, target1), (img2, target2), (img3, target3)]
        *batch 将列表解包为多个参数：(img1, target1), (img2, target2), (img3, target3)
        zip(...) 按位置配对：(img1, img2, img3) 和 (target1, target2, target3)'''

        batched_imgs = batch_padding(imgs, 0, False)
        batched_masks = batch_padding(masks, 255, False)
        # 在 batch 中进行 padding 以保证 batch 内的样本 h，w 尺寸一致

        return batched_imgs, batched_masks