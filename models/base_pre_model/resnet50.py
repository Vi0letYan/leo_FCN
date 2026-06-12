###############################
# 代码描述: ResNet50 模型实现，利用 Bottleneck 模块构建 ResNet 网络
# 作者:Leo
# 创建时间:2026/05/31 21:16:54
###############################

import torch
import torch.nn as nn
from .bottleneck import BottleNeck, Conv1x1, Conv3x3, res_shift



class ResNet(nn.Module):
    def __init__(self, bottleneck, num_blocks_lists,
                 num_classes=1000, replace_stride_with_dilation=None, zero_init_residual=False):
        '''
        ResNet 类，利用 BottleNeck 模块构建 ResNet 网络
        这里实现的是 resnet 结构，所以保留了全部的阶段和全局平均池化、全连接分类器等模块，虽然在 FCN 中不会使用到，但保持完整的 ResNet 结构有助于理解和迁移到其他任务
        后续代码会舍弃全局平均池化和全连接分类器模块

        Args:
            bottleneck: BottleNeck 模块类
            num_blocks_lists: 每个阶段的 Bottleneck 模块数量列表，长度为 4 对应 4 个阶段
            num_classes: 分类类别数，默认为 1000（ImageNet）
            replace_stride_with_dilation: 用空洞卷积替换步长的 bool 列表，长度应为 4，分别对应 ResNet 的4 个阶段
            zero_init_residual: 是否将残差连接的最后一个 BN 层的权重初始化为 0，默认为 False
        '''
        super(ResNet, self).__init__()

        self._norm_layer = nn.BatchNorm2d
        # 定义归一化层，使用 BatchNorm2d
        self.relu = nn.ReLU(inplace=True)
        # 定义 ReLU 激活函数，inplace=True 表示直接在输入上进行修改，节省内存

        self.in_channels = 64
        self.dilation = 1
        # 初始化网络有效输入通道数（RGB图像的 3 通道被处理成 in_channels 通道）和空洞率

        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False, False]
            # 如果没有提供 replace_stride_with_dilation 参数，则默认不使用空洞卷积
        
        
        #############################################
        # 开始构建 ResNet-50
        #############################################
        
        '''初始输入层'''
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=self.in_channels, kernel_size=7,
                               stride=2, padding=3, bias=False)
        # 3 是 RGB 通道数，是第一层的输入通道，self.in_channels 是人为认定的网络的初始有效通道数
        self.bn1 = self._norm_layer(self.in_channels)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage4_out_channels = 2048
        # 记录 bockbone 最后的网络通道数，便于后续衔接自定义输出头

        '''ResNet 的 4 个阶段，每个阶段包含多个 Bottleneck 模块'''
        self.stage1 = self._make_stage(bottleneck, out_channels=256, num_blocks=num_blocks_lists[0],
                                       stride=1, dilate=replace_stride_with_dilation[0])
        
        self.stage2 = self._make_stage(bottleneck, out_channels=512, num_blocks=num_blocks_lists[1],
                                       stride=2, dilate=replace_stride_with_dilation[1])
        
        self.stage3 = self._make_stage(bottleneck, out_channels=1024, num_blocks=num_blocks_lists[2],
                                       stride=2, dilate=replace_stride_with_dilation[2])
        
        self.stage4 = self._make_stage(bottleneck, out_channels=self.stage4_out_channels, num_blocks=num_blocks_lists[3],
                                       stride=2, dilate=replace_stride_with_dilation[3])
        
        
        #############################################
        # resnet-50 后续的全局平均池化和全连接分类器是在做图像分类是使用的
        # 在 FCN 中不会使用
        #############################################
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(2048, num_classes)

        #############################################
        # 初始化所有网络层
        #############################################
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                '''isinstance 函数用于检查 m 是否是 nn.Conv2d 类的实例
                isinstacne(m, (nn.Conv2d, nn.Linear)) 可以同时检查 m 是否是 nn.Conv2d 或 nn.Linear 的实例，符合任一条件即可'''
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # 使用 Kaiming He 初始化方法初始化卷积层权重，适用于 ReLU 激活函数
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                # 将 BatchNorm 层的权重初始化为 1，偏置初始化为 0
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BottleNeck):
                    '''self.modules() 返回网络中所有的子模块，递归地遍历整个网络结构
                    进入这个 if 的 m 是 BottleNeck 模块的实例，所以 m 需要先访问 bn3 （最后一个 bn 层）然后再取权重属性
                    而 isinstance(m, nn.BatchNorm2d) 的 if 进入后，m 就是一个 BatchNorm2d 模块的实例，直接访问 m.weight 就能获取到权重属性'''
                    nn.init.constant_(m.bn3.weight, 0)
                    # 将残差连接的最后一个 BN 层的权重初始化为 0，使得初始状态下残差连接等价于恒等映射，有助于训练深层网络

    
    def _make_stage(self, bottleneck, out_channels,
                    num_blocks, stride=1, dilate=False):
        '''
        组装 ResNet 的一个 stage，包含多层 BottleNeck 模块

        Args:
            bottleneck: BottleNeck 模块类
            out_channels: 当前阶段的输出通道数(需要是 bottleneck.expansion 的倍数)，每个 Bottleneck 模块的中间层通道数 = out_channels / bottleneck.expansion
            num_blocks: 当前阶段的 Bottleneck 模块数量
            stride: 当前阶段第一个 Bottleneck 模块的步长，只对第一个 bottleneck 模块有效，默认为 1
            dilate: 是否使用空洞卷积替换步长，只对第一个 bottleneck 模块有效，默认为 Fals。若开启，则会强制转换 stride=1 并使用空洞卷积
                在 bottleneck 中，conv3x3 保证了即使使用空洞卷积，也保持特征图大小不变
        '''
        resshift = None
        # 初始化尺寸调整模块为 None
        previous_dilation = self.dilation
        # 存储初始的空洞率，用于初始化当前阶段的第一个 Bottleneck 模块

        if dilate:
            self.dilation *= stride
            stride = 1
            '''如果使用了空洞卷积，那么当前阶段的 stride 参数为修改为 1，
            这与不使用空洞卷积时，后续特征图都会发生尺寸变化'''
        
        if stride !=1 or self.in_channels != out_channels:
            resshift = res_shift(self.in_channels, out_channels, stride)
            '''只有第一个 Bottleneck 会使用到 stride 参数导致尺寸发生变化，后续 stride 固定为1，
            所以 resshift 模块和第一个 bottleneck 的 stride 参数保持一致，就能保证残差链接尺寸匹配'''
        
        stage = []
        # 初始化当前阶段的模块列表

        stage.append(bottleneck(self.in_channels, out_channels, stride,
                                resshift, previous_dilation))
        # 添加第一个 Bottleneck 模块，注意第一个模块可能需要下采样，且使用初始的空洞率
        self.in_channels = out_channels
        # 更新网络的有效输入通道数为当前阶段的输出通道数

        for _ in range(1, num_blocks):
            stage.append(bottleneck(self.in_channels, out_channels, stride=1,
                                    dilation=self.dilation))
            # 添加后续的 Bottleneck 模块，步长固定为 1，空洞率为当前阶段的空洞率，通道数不变
        
        stage_block = nn.Sequential(*stage)
        '''将当前阶段的模块列表转换为 nn.Sequential 模块，便于在 forward 函数中调用
        * 是 unpacking 操作符，nn.Sequential(*stage) == nn.Sequential(stage[0], stage[1], ..., stage[num_blocks-1])'''
        
        return stage_block
    
    def forward(self, x):
        '''
        前向传播，在 FCN 中使用 ResNet 类的时候，根本不会调用 forward 函数
        完整实现 ResNet 的 forward 函数有助于理解 ResNet 的整体结构和数据流动，迁移到其他任务时也能直接使用这个完整的 ResNet 模型
        
        Args:
            x: 输入图像张量，形状为 (batch_size, 3, H, W)。torch 是 channel first 的格式，3 是 RGB 通道数
        '''

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # 第一个 CBR block

        x = self.maxpool(x)
        # 最大池化层，进一步下采样

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        # ResNet 的 4 个阶段，每个阶段包含多个 Bottleneck 模块

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        # 全局平均池化和全连接分类器，生成最终的分类输出。后续的 FCN 会舍弃

        return x

def resnet(block, num_blocks_lists, **kwargs):
    '''
    ResNet 通用构造函数，根据提供的 Bottleneck 模块类和每个阶段的模块数量列表构建 ResNet 网络

    Args:
        block: BottleNeck 模块类
        num_blocks_lists: 每个阶段的 Bottleneck 模块数量列表，长度为 4 对应 4 个阶段
        **kwargs: 其他可选参数，传递给 ResNet 类的构造函数
    Returns:
        ResNet 模型实例
    '''

    model = ResNet(block, num_blocks_lists, **kwargs)
    '''**kwargs 是 python 的 关键字参数收集/解包
    收集（在函数定义中）：把所有未明确定义的关键字参数收集成一个字典
    解包（在函数调用中）：把字典展开为关键字参数传给函数'''
    return model


def resnet50(**kwargs):
    '''
    构建 ResNet-50 模型，ResNet-50 的 Bottleneck 模块数量列表为 [3, 4, 6, 3]

    Args:
        **kwargs: 其他可选参数，传递给 ResNet 类的构造函数
    Returns:
        ResNet-50 模型实例
    '''
    return resnet(BottleNeck, [3, 4, 6, 3], **kwargs)