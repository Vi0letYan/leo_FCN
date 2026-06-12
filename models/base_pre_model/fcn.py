###############################
# 代码描述: FCN 模型的实现
# 作者: Leo
# 创建时间: 2026/06/02 16:55:41
###############################

import torch
from torch import nn
from torch.nn import functional as F
from .resnet50 import resnet50

from collections import OrderedDict
'''OrderedDict() 是 Python collections 模块中的一个字典子类，它会记住元素插入的顺序
nn.ModuleDict（父类）和 PyTorch 的许多接口显式使用 OrderedDict 作为约定，语义上更清晰地表达"顺序很重要"
'''
from typing import Dict



#############################################
# 构建中间层提取器，提取 ResNet 的部分网络层作为 FCN 的骨干网络
#############################################

class LayerGetter(nn.ModuleDict):
    def __init__(self, model: nn.Module, target_layers: Dict[str, str]):
        '''
        初始化 LayerGetter 类
        单独做一个网络层提取类，目的是可以使用 ResNet 的预训练权重。提取的层可以直接使用 ResNet 进行目标分类的预训练权重然后继续训练
        Args:
            model: 输入的模型，用于从中提取部分网络层
            target_layers: 一个字典，指定要返回的目标网络层及其对应的输出名称
        '''

        if not set(target_layers).issubset([name for name, _ in model.named_children()]):
            raise ValueError("target_layers are not present in model")
        '''model.named_children() 返回模型直接子模块 [("conv1", Conv2d(...)), ("bn1", BatchNorm2d(...)), ("layer1", Sequential(...)), ...]
        [name for name, _ in model.named_children()] 列表推导式，只取名称，_ 表示忽略模块本身 ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]
        set(target_layers) 将字典转为集合，只取键 {"conv1", "layer1", "layer2", "layer3", "layer4"}
        .issubset(...) 判断是否是子集，即 target_layers 的所有键是否都存在于模型的子模块名中'''

        ori_target_layers = target_layers
        # 保存原始的 target_layers 字典，防止修改
        target_layers = {str(k): str(v) for k,v in target_layers.items()}
        # 将字典的键和值转换为字符串类型


        #############################################
        # 重新构建 backbone（骨干网络），仅保留需要的层
        #############################################
        layers = OrderedDict()
        # 使用 OrderedDict 来保存需要的层，强调保持插入顺序
        for name, module in model.named_children():
            layers[name] = module
            # layers 是一个有序字典，保存了模型的所有直接子模块（不无限递归），键是模块名称，值是模块本身
            if name in target_layers:
                del target_layers[name]
                #  如果当前层是需要的目标层，则从 target_layers 字典中删除它，表示已经处理过了
            if not target_layers:
                break
                # 如果 target_layers 字典已经空了，说明所有需要的层都已经处理完了，停止循环
        
        super(LayerGetter, self).__init__(layers)
        '''使用 nn.ModuleDict 初始化，保存需要的层
        上述循环构建的新的有序字典 layers 只是提取了需要的层的名称和模块本身，并没有真正构建一个新的网络结构
        通过调用父类 nn.ModuleDict 的构造函数 super(LayerGetter, self).__init__(layers)，将这个有序字典传递给 ModuleDict 来构建新网络结构'''

        self.target_layers = ori_target_layers
        # 保存原始的目标网络层字典


    def forward(self, x):
        '''
        定义前向传播操作，提取指定的目标网络层

        __init__ 函数中，通过super().__init__(layers) 把截取的层注册进了这个 ModuleDict。所以 self 现在就是一个字典，内容类似：
        {
            "conv1":   Conv2d(...),
            "bn1":     BatchNorm2d(...),
            "relu":    ReLU(),
            "maxpool": MaxPool2d(...),
            "stage1":  Sequential(...),
            "stage2":  Sequential(...),
            "stage3":  Sequential(...),
            "stage4":  Sequential(...),
        }

        Args:
            x: 输入数据，通常是一个图像或特征图

        Returns:
            Dict[str, Tensor]: 一个字典，包含目标网络层的特征
        '''
        out = OrderedDict()
        # 创建一个 OrderedDict 用来存储目标网络层的输出，强调保持插入顺序
        for name, module in self.items():
            x = module(x)
            # 将输入 x 传递给当前层，得到输出
            if name in self.target_layers:
                out_name = self.target_layers[name]
                out[out_name] = x
                '''如果 self.target_layers 是 {'stage3': 'aux', 'stage4': 'out'}
                out 最终返回 {"aux": stage3的特征图, "out": stage4的特征图}'''
        
        return out



#############################################
# 构建 FCN 的语义分割输出头部
#############################################

class Head(nn.Sequential):
    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        '''
        输出头并没有特殊的地方，只是简单的全卷积层连接
        意义在于，将 backbone 进行分离模块化，backbone 就可以直接使用成熟的预训练模型，再接入自定义的简单 head 就可以快速实现自己的特殊功能
        '''
        inter_channels = in_channels // 4
        # 计算中间通道数，通常将输入通道数减少到四分之一

        head_block = [
            nn.Conv2d(in_channels, inter_channels, 3,
                      padding=1, bias=False),
            # 特征图尺寸不变，通道数变为 1/4
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Conv2d(inter_channels, out_channels, 1)
        ]

        super(Head, self).__init__(*head_block)
        '''用父类（nn.Sequential）进行初始化，传入的参数为*head_block
        等价于 nn.Sequential(unpacking head_block)'''



#############################################
# 构建完整 FCN 网络结构
#############################################

class FCN(nn.Module):
    def __init__(self, backbone, head):
        '''
        构建 FCN 网络，组合 backbone， head
        这样可以便捷的替换 backbone head
        更有模块化

        Args:
            backbone: 特征提取网络，ResNet 中提取的部分网络层
            head: 主干网络后的检测头层
        '''

        super(FCN, self).__init__()

        self.backbone = backbone
        self.head = head
        # 初始化成员变量 backbone head

    def forward(self, x):
        input_shape = x.shape[-2:]
        # x 的总尺寸为 (batch, channels, height, width)；[-2:] 表示从倒数第二个元素开始取到末尾

        result = OrderedDict()
        '''初始化 result 顺序字典
        如果有多头输出，那么所有的输出都被保存在 result 中'''

        x = self.backbone(x)['out']
        # backbone 是通过 LayerGetter 获得的，其前向传播最终输出的也是一个顺序字典，包含了我们自定义需要的所有网络层的输出
        x = self.head(x)
        # 衔接输出头

        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
        '''使用双线性差值将 head 输出调整到与 RGB 原图相同的尺寸
        align_corners=False 为中心对齐，不被压缩；align_corners=True 为角点对齐，边缘被压缩'''

        result['out'] = x
        # 这里实际上硬编码了 result 顺序字典只有一个键值对，浪费了 target_layers 的灵活性
        return result
    


#############################################
# 便捷创建 fcn 网络的
#############################################

def FCN_ResNet50(num_classes=21, pretrain_backbone_path=None, zero_init_residual=False):
    '''
    使用 ResNet50 中的部分网络层作为 backbone 的 FCN，类别为 20类 + 背景

    Args:
        num_classes: 包含背景在内的总类别数
    
    Return:
        model: 创建好的 FCN 网络
    '''

    resnet = resnet50(replace_stride_with_dilation=[False, False, True, True], zero_init_residual=zero_init_residual)
    # 创建 resnet 网络，用于后续网络提取

    target_layers = {'stage4': 'out'}
    # stage4 必须是 resnet50 中的直接子模块的名称；out 是人为自由协定的，但是需要和前序定义代码保持一致（失去了灵活性，实际上和硬编码没有区别，有待改进）

    backbone = LayerGetter(resnet, target_layers)
    # 提取 resnet50 中我们需要的层的目标输出。允许多输出提取

    head_in_channels = resnet.stage4_out_channels
    # 记录目标层最后的通道数
    head = Head(head_in_channels, num_classes, 0.1)
    # 创建输出头，重构通道数为类别数

    model = FCN(backbone, head)
    # 组合 FCN

    #############################################
    # 加载预训练权重
    #############################################
    '''
    使用别人的部分权重的最低要求是：想加载的那些参数，其 tensor shape（形状）必须完全一致

    名称（key）不需要一一对应。可以通过以下方式处理 key 不匹配：
    strict=False：跳过名称不匹配的参数
    手动建立映射：把预训练权重的 key 重命名为你的模型的 key
    '''
    if pretrain_backbone_path is not None:
        pretrain_dict = torch.load(pretrain_backbone_path, map_location='cpu')
        # 加载预训练模型参数

        # 建立 key 映射：预训练权重 key -> 自定义模型 key
        key_mapping = {}
        for k in pretrain_dict.keys():
            new_k = k
            # 1. layer -> stage 映射
            new_k = new_k.replace('backbone.layer1.', 'backbone.stage1.')
            new_k = new_k.replace('backbone.layer2.', 'backbone.stage2.')
            new_k = new_k.replace('backbone.layer3.', 'backbone.stage3.')
            new_k = new_k.replace('backbone.layer4.', 'backbone.stage4.')
            # self.downsample 属性我并没有修改，所以不需要映射
            # 2. classifier -> head 映射
            new_k = new_k.replace('classifier.', 'head.')
            key_mapping[k] = new_k


        model_dict = model.state_dict()
        # 取出模型当前所有的参数字典，key 是参数名（仍然是我自定义的模型参数名）， value 暂时是随机初始化的权重 tensor
        '''
        {
            "backbone.stage1.0.conv1.weight": tensor(...),  # 随机值
            "backbone.stage1.0.bn1.weight":  tensor(...),   # 随机值
            "head.4.weight":                 tensor(...),   # 随机值
            ...共 N 个
        }
        '''
        mapped_dict = {}
        # 创建一个空字典，用来存放最终确认可以加载的参数。
        for old_k, new_k in key_mapping.items():
            '''
            遍历上面构建好的映射表
            old_k 是预训练权重的原始 key（如 backbone.layer1.0.conv1.weight）
            new_k 是映射后的 key（如 backbone.stage1.0.conv1.weight）
            '''
            if new_k in model_dict and pretrain_dict[old_k].shape == model_dict[new_k].shape:
                '''
                new_k in model_dict：翻译后的 key 在自定义模型中确实存在。如果预训练权重里有模型不需要的层（如 avgpool、fc），翻译后的 key 在 model_dict 里找不到，就会被跳过
                shape 一致：预训练的 tensor 形状和你模型对应参数的形状完全相同。比如都是 [256, 64, 1, 1]。如果 num_classes 不同导致 head 最后一层形状不匹配，也会被跳过。
                '''
                mapped_dict[new_k] = pretrain_dict[old_k]
                # 就把预训练的权重值（tensor）存入 mapped_dict
            else:
                print(f"跳过: {old_k} -> {new_k}")

        model_dict.update(mapped_dict)
        # 用预训练权重覆盖 model_dict 中对应的值。没被覆盖的参数保持随机初始化。mapped_dict 不需要是顺序字典，model_dict.update 是通过 key 名称匹配的
        model.load_state_dict(model_dict, strict=False)
        # 把更新后的完整字典加载回模型。strict=False 跳过名称不匹配的参数（更鲁棒）
        print(f"成功加载 {len(mapped_dict)}/{len(model_dict)} 个预训练参数")

    return model