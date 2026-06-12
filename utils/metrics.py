###############################
# 代码描述: 所有评估指标函数
# 作者: Leo
# 创建时间: 2026/06/06 10:45:19
###############################


import torch
import torch.nn as nn


#############################################
# 辅助函数
#############################################

def classes_pixels_extraction(predicts, masks, index_class):
    '''
    便捷快速提取 predicts masks 中的某类别像素位置
    Args:
        predicts: 确定类别后的模型输出，(B, H, W)
        masks: mask label (B, H, W)
        index_class: 需要被提取的类别索引
    Return:
        single_class_predicts: 同尺寸 bool 张量
        single_class_masks: 同尺寸 bool 张量
        inter: 单类别交集，同尺寸 bool 张量
        union: 单类别并集，同尺寸 bool 张量
    '''

    with torch.no_grad():
        # 每个类别单独计算 PA
        single_class_masks = (masks == index_class)
        # 选出 masks 中类别为 i 的位置。single_class_masks 是一个同尺寸 bool 张量，是 i 类的地方为 1，否则为 0
        single_class_predicts = (predicts == index_class)

        inter = torch.logical_and(single_class_masks, single_class_predicts)
        # 逻辑与，同尺寸 bool 张量，计算交集
        union = torch.logical_or(single_class_masks, single_class_predicts)
        # 逻辑或，同尺寸 bool 张量，计算并集

        return single_class_masks, single_class_predicts, inter, union
    


#############################################
# 评估指标函数
#############################################


def pixel_accuracy(outputs, masks):
    '''
    计算像素准确率：
        PA = 正确预测的像素数 / 总像素数
    
    Args:
        outputs: 模型输出 (B, C, H, W)。channels 用来表示 one-hot 类别
        masks: mask label (B, H, W)，固定类别，所以没有 channel 维度
    Return:
        PA
    '''
    with torch.no_grad():
        _,predicts = torch.max(outputs, 1)
        # 类别维度取最大值，确认类别
        correct = (predicts == masks).float()
        # 逐个维度比较 predicts mask，相同的为 1；不同的为 0
        correct_pixels = correct.sum().item()
        # .sum() 表示求和，因为比对想同的地方为 1，.item() 是将张量转换为 py 标量
        total_pixels = masks.numel()
        # .numel() 返回像素总个数

        PA = correct_pixels / total_pixels
        
        return PA



def mean_accuracy(outputs, masks, num_classes):
    '''
    平均像素准确率，MPA
    对每个类别 分别计算该类的像素准确率
    
    Args:
        outputs: 模型输出，(B, C, H, W)
        masks: mask label (B, H, W)
        num_classes: 总类别数 + 背景类别
    Return:
        MPA
    '''
    with torch.no_grad():
        _, predicts = torch.max(outputs, dim=1)

        accuracies = []
        for i in range(num_classes):
            single_class_masks, _, intersction, _ = classes_pixels_extraction(predicts, masks, i)
            # _ 表示忽略无需要的变量
            intersection_pixels = intersction.sum().item()
            total_pixels = single_class_masks.sum().item()

            if total_pixels > 0:
                # 图片中存在的类别才进行统计
                acc = intersection_pixels / total_pixels
                accuracies.append(acc)
            
        if len(accuracies) == 0:
            # 如果所有类都没有
            return 0.0
        else:
            MPA = sum(accuracies) / len(accuracies)
            return MPA
            

def mean_iou(outputs, masks, num_classes):
    '''
    计算平均 IoU
    Args:
        outputs: 模型输出，(B, C, H, W)
        masks: mask label (B, H, W)
        num_classes: 总类别数 + 背景类别
    Return:
        MIoU
    '''
    with torch.no_grad():
        _, predicts = torch.max(outputs, dim=1)

        ious = []
        for i in range(num_classes):
            single_class_masks, _, intersction, union = classes_pixels_extraction(predicts, masks, i)

            if single_class_masks.sum().item() > 0:
                intersction = intersction.sum().item()
                union = union.sum().item()
                ious.append(intersction / union if union > 0 else 0.0)
            
        if len(ious) == 0:
            return 0.0
        else:
            MIoU = sum(ious) / len(ious)
            return MIoU
        

def frequency_weighted_iou(outputs, masks, num_classes):
    '''
    计算加权平均 IoU，权重为像素大小
    Args:
        outputs: 模型输出，(B, C, H, W)
        masks: mask label (B, H, W)
        num_classes: 总类别数 + 背景类别
    Return:
        FWIoU
    '''
    with torch.no_grad():
        _, predicts = torch.max(outputs, dim=1)
        ious = []
        frequencies = []
        for i in range(num_classes):
            single_class_masks, _, intersction, union = classes_pixels_extraction(predicts, masks, i)
            freq = single_class_masks.sum().item()
            # 记录当前类别 mask 总像素数，后续用于计算权重
            frequencies.append(freq)
            intersction = intersction.sum().item()
            union = union.sum().item()
            ious.append((intersction / union) if union > 0 else 0.0)

        total = sum(frequencies)
        if total == 0:
            return 0.0
        else:
            FWIoU = sum(f*iou for f, iou in zip(frequencies, ious)) / total
            '''zip(frequencies, ious) — 将两个列表逐元素配对，如 [(f0, iou0), (f1, iou1), ...]
            for f, iou in zip(...) — 元组解包，每次迭代取出一对 f 和 iou'''
            return FWIoU