###############################
# 代码描述: ResNet 中的 Bottleneck 模块实现
# 作者:Leo
# 创建时间:2026/05/31 21:16:32
###############################


"""
构建：
基础 conv -> BN -> ReLU 的 conv1x1 conv3x3 模块
基础 downsample 模块
携带残差连接判断的 bottleneck 模块
"""

import torch
import torch.nn as nn



#############################################
# 常用卷积模块单独实现
#############################################


def Conv1x1(in_channels, out_channels, stride=1):
    '''
    1x1 卷积模块。用于提取特征并调整通道数

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长
    
    Returns:
        conv1x1: 1x1 卷积模块
    '''

    conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                       stride=stride, bias=False)
    return conv1x1


def Conv3x3(in_channels, out_channels, stride=1,
            dilation=1):
    '''
    3x3 卷积模块。用于提取特征，保持空间尺寸不变（通过 padding 实现）

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长
        dilation: 空洞卷积的空洞率
    
    Returns:
        conv3x3: 3x3 卷积模块
    '''
    conv3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                        stride=stride, padding=dilation, groups=1,
                        bias=False, dilation=dilation)
    # 这里 padding=dilation 保持 stride=1 的情况下输出特征图的尺寸不变，若 stride>1 则仍会发生下采样
    
    return conv3x3

def res_shift(in_channels, out_channels, stride):
    '''
    每个 stage 的第一个 Bottlenck 模块可能输入输出尺寸不同，需要对输入特征图进行调整后在进行残差链接
    1x1 的卷积恰好可以同时调整特征图尺寸和通道数

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长
    '''
    downsample = nn.Sequential(
        Conv1x1(in_channels, out_channels, stride),
        nn.BatchNorm2d(out_channels),
    )
    return downsample



#############################################
# BottleNeck 模块实现
#############################################


class BottleNeck(nn.Module):
    expansion = 4
    # 最终输出通道数 = 中间层通道数 * expansion

    def __init__(self, in_channels, out_channels, stride=1,
                 downsample=None, dilation=1):
        '''
        BottleNeck 类
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            stride: conv3x3 的步长
            downsample: 下采样模块
            dilation: conv3x3 空洞卷积的空洞率
        '''

        super(BottleNeck, self).__init__()
        # 初始化父类 nn.Module 中的方法，便于使用 self. 方法进行父类函数调用

        norm_layer = nn.BatchNorm2d
        # 定义归一化层，使用 BatchNorm2d

        mid_channels = out_channels // self.expansion
        # 中间层通道数 = 输出通道数 / expansion

        self.conv1 = Conv1x1(in_channels, mid_channels)
        self.bn1 = norm_layer(mid_channels)
        # 第一层 1x1 卷积，调整通道数
        
        self.conv2 = Conv3x3(mid_channels, mid_channels, stride,
                             dilation)
        self.bn2 = norm_layer(mid_channels)
        # 第二层 3x3 卷积，提取特征，保持空间尺寸不变

        self.conv3 = Conv1x1(mid_channels, out_channels)
        self.bn3 = norm_layer(out_channels)
        # 第三层 1x1 卷积，调整通道数

        self.relu = nn.ReLU(inplace=True)
        # ReLU 激活函数, inplace=True 表示直接在输入上进行修改，节省内存

        self.downsample = downsample
        # 下采样模块，用于调整残差连接的尺寸和通道数

        self.stride = stride
        # 存储 conv3x3 的步长


    def forward(self, x):
        identity = x
        # 保存输入特征图作为残差连接的输入，避免后续修改 x 无法溯源。（当前代码中是冗余无效的）

        out = self.conv1(x)
        # 经过 conv1 卷积并不会改变 x 自己的值，而是创建了新的特征图 out
        out = self.bn1(out)
        out = self.relu(out)
        # out 的值被直接修改了，但是 x,identity 的值不变，仍是输入特征图

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)
            # 如果存在下采样模块，则对输入特征图进行下采样

        out += identity
        # 残差链接，将输入特征图（可能经过下采样）与卷积输出相加

        out = self.relu(out)
        # 最后经过 ReLU 激活函数

        return out