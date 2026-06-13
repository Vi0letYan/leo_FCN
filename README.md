# 写在前面

这是一个跟随 炮哥 https://space.bilibili.com/299876864?spm_id_from=333.1387.favlist.content.click 学习 FCN 的学习笔记

## 环境配置

创建 conda 环境
```shell
conda create -n FCN python=3.10 -y
conda activate FCN
```

使用清华源加速
下载 torch
```shell
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu116
```

安装依赖
```shell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 模型架构

### 模型架构总览

images input -> backbone (ResNet50) -> head -> output

### BACKBONE

如果想要使用别人已经训练好的 resnet50 作为 backbone，那么我们构建的网络的最低要求：
**所有网络层的 shape 必须一致。**
名称最好一致，但是如果不一致可以通过 mapping 的形式进行修改

#### BOTTLENECK

resnet50 由多个 bottleneck 组成，是其中的基础 block

bottleneck 是一个标准的继承 nn.Module 的网络层类，利用init forward 标准函数进行构建

forward 流程:
input -> con1x1 -> BN -> relu -> conv3x3 -> BN -> relu -> conv1x1 -> 残差链接（可选）-> relu -> output

### RESNET

利用 bottleneck 组建多个 stage ，串联成为一个更大的网络

resnet 同样是一个标准的继承 nn.Module 的网络层类，利用init forward 标准函数进行构建。
额外多一个内部成员函数 _make_stage 用于较为复杂的连接多个 block ，每个 block 是一个 bottleneck

_make_stage:
根据 replace_stride_with_dilation 判断第一个 block 进行 stride=2 的下采样（特征图尺寸下降）还是替换为空洞卷积（做了处理虽然使用了空洞卷积但是利用 padding 保持特征图尺寸） -> 单独处理第一个 block （下采样 or 维持特征图尺寸的空洞卷积） -> 使用 nn.Sequential 循环进行多个相同参数的 block 串联

forward:
images input -> conv2d -> BN -> relu -> maxpool -> 使用 _make_stage 循环创建的 4 个 stage -> avgpool -> flatten -> linear

ps:
1. resnet 类是完整功能的整体网络，所以有 img input
2. 这里实现的是分类任务的 resnet 网络，所以包含 flatten linear ，逻辑上可以不用存在，但是可以学习到完整的经典 resnet 网络和之后的网络层提取


### FCN

利用简单的 backbone head 组合而成即可

FCN 类同样是标准的继承 nn.Module 类

LayerGetter 类，是一个继承 nn.ModuleDict 类。 nn.ModuleDict 本身继承自 nn.Module，在访问子模块的时候可以使用字典访问，self['layer1'], 遍历使用 self.items()。提供的额外接口可以让我们目的明确的提取我们想要的网络层输出。同样是 init forward 两个函数

LayerGetter：
创建一个 OrderedDict 存储目标网络层的输出 -> 使用 self.items() 循环读取所有网络层 -> 找到需要的网络层，self.target_layers 是 {'stage3': 'aux', 'stage4': 'out'}，最终返回 {"aux": stage3的特征图, "out": stage4的特征图}

HEAD：
input -> conv2d -> BN -> relu -> dropout -> conv2d

FCN:
获取 image input 的尺寸，用于最后的上采样 -> 创建 result 顺序字典，存储 LayerGetter 提取的目标网络层输出 -> backbone -> head

## 训练架构

### 整体 train 架构

确定 GPU 索引 -> 创建训练产生的模型和指标图像的路径文件夹 -> 利用自定义 VOCData 创建 train val 两个 dataset -> 利用 torch.utils.data.DataLoadr 加载 trian val 两个 dataset -> 创建自定义的网络模型，并转移至目标训练设备 -> 利用 torch.optim.SGD 创建优化器 -> 利用 torch.cuda.amp.GradScaler 创建 amp 自定混合精度训练 -> 根据 epochs 数循环运行每个 epoch 并获取 loss -> 循环内每个 epoch 结束后衔接 evaluate 并获取 metircs

### DATASET PROCESS

用于文件分割，train val test。随机分割索引并产生对应的 txt 文件

### DATASEAT

VOCData 是一个继承标准 data.Dataset 的类，用于创建我们需要的数据集。其中必须实现的最少两个标准函数 getitem len。getitem 用于使用索引直接读取到原始输入图像+label的元组，便于提取样本；len 用于读取整个数据集大小

通过文件路径读取文件。设计细节是 train val 的区别不通过具体文件夹分类，而是通过 txt 文件获得 trian val 对应的文件索引，避免重复复制文件

### METRICS

评估指标计算，以 batch 为单位计算各类指标。分别计算了：
1. PA = 正确预测的像素数 / 总像素数
2. 对每个类别 分别计算该类的像素准确率，然后按类别平均
3. 对每个类别 分别计算 IoU，然后按类别平均
4. 对每个类别 分别计算 IoU，然后按类别平均。单增加权重系数，为每个类别像素的数量占比

### ENGINE

**最核心的部分**：定义了 loss 函数，一个 epoch 的 trian 流程，一次 eval 的流程

loss 函数：使用交叉熵损失进行 loss 计算，并忽略像素值为 255 的地方（我们为了 batch 内尺寸一样，手动填充的 padding 部分）

train_one_epoch：trian 一个 epoch 的流程
1. 模型设为训练模式
2. 以 batch 为单位开始循环，循环完整个 epoch
3. 开启 amp 的情况下将一个 batch 中的所有原始 image 输入给模型，得到输出，并使用自定义的 loss 函数进行 loss 计算
4. 清空上一次 backward 残留的梯度，然后进行新一轮 backward
5. 打印 train 过程信息便于查看


## 探究实验

实验以 Mean Accuracy 作为核心指标


### pretrained 的作用

baseline 训练结果（没有开启transforms、dynamic-background-weight、zero-init-residual）：
![baseline](run/train/baseline_amp-True_dynamic_bg_weight-False_lr_backbone-0.1_lr_head-0.1_num_classes-21_transforms-False_zero_init_residual-False_exp/metrics_curve.png)

pretrained 训练结果（没有开启transforms、dynamic-background-weight、zero-init-residual）：
![pretrained](run/train/pretrained_dynamic_bg_weight-False_lr_backbone-0.1_lr_head-0.1_num_classes-21_transforms-False_zero_init_residual-False_exp/metrics_curve.png)

大型网络从 0 开始训练的可能性几乎为 0

只是做一个简单的 21 分类语义分割任务在没有预训练模型的情况下需要漫长的时间进行收敛，并且效果非常一般

而增加预训练权重即使使用完全相同的超参数配置（与 baseline 保持相同的超高学习率0.1也快速收敛）
MP 指标快速达到了 0.6 以上


### transform 的作用

baseline + transforms 训练结果：
![baselien](run/train/baseline_amp-True_dynamic_bg_weight-False_lr_backbone-0.1_lr_head-0.1_num_classes-21_transforms-True_zero_init_residual-False_exp/metrics_curve.png)

pretrained + transforms 训练结果：
![pretrianed](run/train/pretrained_dynamic_bg_weight-False_lr_backbone-0.1_lr_head-0.1_num_classes-21_transforms-True_zero_init_residual-False_exp/metrics_curve.png)

transforms 这种数据增强（随机旋转变换切割图像）的操作，实际效果都不是很好，不论是否使用了预训练权重，增加了 transforms 操作后训练效果都有所下降

pretrained + transforms 100 epochs 训练结果：
![pretrianed](run/train/pretrained_dynamic_bg_weight-False_lr_backbone-0.1_lr_head-0.1_num_classes-21_transforms-True_zero_init_residual-False_exp1/metrics_curve.png)

transforms 引入了更多的特征，所以推测可能是增加了学习时间但是性能上限增加了，所以增加更多的 epochs；
奇怪的是增加了双倍的 epochs 数但是总性能却没有提升甚至下降了，看起来像是提前知道了性能上限然后放慢了学习速度。需要补充更多的 epochs 实验以进行观察


### amp 的作用

使用 resnet50 作为 backbone 的情况下，不开启 amp 会使用 15.5G 的显存，在 4090laptop 上无法训练。
开启 amp 后显存仅占用 12.9G


### dynamic_bg_weight 的作用

这是我增加的一个 动态背景权重 的动态 loss

如果图像中的背景占比很大，那么会出现模型只学习背景的局部最优状态。比如整个数据集的平均背景类别占据了 0.5

计算 loss 时，根据一组 batch 内所有 imgs 的背景 ratio，以 1 - ratio 作为背景的 loss 权重，这样背景比重越大的 batch 其权重越小，避免只学习到背景


### zero_init_residual 的作用


### bottleneck 中密集 BN 层的作用



### 空洞卷积的作用


### bias 的作用