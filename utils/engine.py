###############################
# 代码描述: 核心驱动程序，包含 训练循环、评估循环、损失函数、学习率调度
# 作者: Leo
# 创建时间: 2026/06/05 23:54:31
###############################

import torch
from torch import nn
import time

from .metrics import pixel_accuracy, mean_accuracy, mean_iou, frequency_weighted_iou
# 导入 metric 中的评估函数


# 终端颜色
class LogColor:
    GREEN = "\033[1;32m"
    YELLOW = "\033[1;33m"
    RED = "\033[1;31m"
    RESET = "\033[0m"
    BLUE = "\033[1;34m"

#############################################
# 自定义损失函数
#############################################

def criterion(outputs, masks, num_classes=21, dynamic_bg_weight=False):
    '''
    交叉熵损失，自定义忽略 255 像素
    
    Args:
        outputs: torchvision FCN 模型的标准输出格式（OrderedDict）,每个键是预测的名称（例如 'out' 或 'aux'）,每个值是对应的预测张量
        masks: label ,包含每个像素的真实标签。是 padding 后的结果

    Return:
        losses: dict，存储所有预测结果层的 loss，对应 outputs 中的键值对个数
        weighted_loss: tensor, 加权后的总 loss
    '''
    losses = {}
    # 初始化空 losses 字典，用于存储预测结果的损失
    weighted_loss = torch.tensor(0.0, device=masks.device)

    class_weights = torch.ones(num_classes, device=masks.device)
    # 创建一个长度为 num_classes 的值全部为 1 的张量，用于初始化每个类别的 loss 权重
    if dynamic_bg_weight:
        # 自定义背景 loss ，避免只学习背景
        valid_masks = (masks != 255)
        # 排除 padding 部分的无效背景，valid_masks 是一个与 masks 同尺寸的 bool 类型张量
        total_valid = valid_masks.sum().item()
        # 计算一个 batch 中所有的有效像素
        background_ratio = (masks[valid_masks] == 0).sum().item() / total_valid
        # masks[valid_masks] 是选出所有的有效像素部分，== 0 寻找到背景像素，最后求和
        class_weights[0] = 1.0 - background_ratio

    for name, x in outputs.items():
        losses[name] = nn.functional.cross_entropy(x, masks, weight=class_weights, ignore_index=255)
        # 计算交叉熵损失，并忽略 mask 中所有像素为 255 的地方。传入每个类别的 loss 权重
        if name == 'out':
            weighted_loss += losses[name]
        else:
            weighted_loss += 0.5 * losses[name]
        # 冗余保留了 losses[name] 的查询结构，可以后续访问

    return weighted_loss, losses



#############################################
# train 流程
#############################################

def train_one_epoch(model, optimizer, data_loader,
                    device, epoch, train_epoch,
                    gpu_used, lr_scheduler, scaler=None,
                    num_classes=21, dynamic_bg_weight=False):
    '''
    一个 epoch 中训练的全流程
    训练完整的一轮数据集

    Args:
        model: nn.Module 类型，自定义的网络模型
        optimizer: optim.Optimizer 类型，传入优化器
        data_loader: utils.data.DataLoader 类型，传入自定义的 dataloader 类
        device: torch.device 类型，使用设备的索引
        epoch: int, 当前 epoch 索引
        train_epoch: int, 总 epoch 数
        gpu_used: float, 显示 GPU 显存占用情况
        lr_scheduler: optim.lr_scheduler.LambdaLR 类型，学习率调度器
        scaler: torch.cuda.amp.GradScaler 混合精度训练的梯度缩放器
            在 FP16 训练时，梯度值可能非常小而下溢为 0。GradScaler 通过以下三步解决这个问题：
            scaler.scale(loss).backward() — 将 loss 放大一个倍数后再反向传播，防止 FP16 梯度下溢
            scaler.step(optimizer) — 先将梯度缩回原始尺度，再执行 optimizer.step()
            scaler.update() — 动态调整放大倍数：如果没有出现 inf/NaN 就增大倍数，否则减小
        num_classes: int 类别数量
        dynamic_bg_weight: bool 是否开启背景类别动态 loss 权重
    Return:
        epoch_mean_loss: 本 epoch 的平均 loss
    '''
    model.train()
    # 模型设置为训练模式

    epoch_loss = 0.0

    for batch_idx, (imgs, masks) in enumerate(data_loader):
        '''enumerate(data_loader)：遍历 data_loader，返回 (索引, 元素) 的二元组，即 (batch_idx, item)
        (image, target)：对 item 进行元组解包。因为 DataLoader 每次迭代返回的是 (图像batch, 标签batch) 这样一个二元组，所以可以直接拆成两个变量'''
        imgs, masks = imgs.to(device), masks.to(device)
        # imgs masks 放入目标设备中

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            '''torch.cuda.amp.autocast 是一个上下文管理器，用于自动混合精度（AMP）。在其作用域内，PyTorch 会自动将部分运算从 FP32 降为 FP16 以加速计算
            enabled=scaler is not None 就会启用， 否则如同没有这个 with
            with 语句 — 只有 with 块内的代码（model(image) 和 criterion(output, target)）受 autocast 影响，块外的反向传播不受影响'''
            outputs = model(imgs)
            '''前向传播一个 batch 的所有图片
            自定义的 model 前向传播最后的结果是一个 OrderedDict() 类型，键为自定义名称，值是对应的预测张量'''
            loss, _ = criterion(outputs, masks, num_classes, dynamic_bg_weight)
            # 计算自定义的交叉熵 loss

        optimizer.zero_grad()
        # 清理上次 backward 的梯度残留

        if scaler is not None:
            scaler.scale(loss).backward()  # 缩放损失并反向传播
            scaler.step(optimizer)  # 更新优化器
            scaler.update()  # 更新缩放因子
        else:
            # 简单 backward 并优化
            loss.backward()
            # 反向传播，沿着计算图从 loss 用链式法则计算每个参数的梯度，并写入各参数的 .grad 属性中
            optimizer.step()
            # 参数更新，根据 .grad 中的梯度和优化算法进行权重更新

        epoch_loss += loss.item()
        # 累计当前 batch 的 loss 值。.item 将 torch 张量转化为 py 标量，避免持有 loss 的整个计算图导致内存泄漏

        lr_scheduler.step()
        # 动态学习率，在此 step 进行更新。分为 warmup 和衰减阶段。更新仅与 step 数相关

        lr = optimizer.param_groups[0]['lr']
        # 获取更新后的 lr 数值用于打印日志

        if batch_idx == 0:  # 只在第一个 batch 打印标题
            print(f"{LogColor.GREEN}Epoch{LogColor.RESET}{' ' * 12}"
                  f"{LogColor.YELLOW}data_num{LogColor.RESET}{' ' * 12}"
                  f"{LogColor.YELLOW}GPU Mem{LogColor.RESET}{' ' * 12}"
                  f"{LogColor.YELLOW}Loss{LogColor.RESET}{' ' * 12}"
                  f"{LogColor.YELLOW}LR{LogColor.RESET}{' ' * 12}"
                  f"{LogColor.YELLOW}Image_size{LogColor.RESET}{' ' * 12}"
                  )
        
        # 每10个batch打印一次信息
        Epoch_len = len("Epoch") + 12 - len(str(f"{epoch + 1}/{train_epoch}"))
        batch_len = len("data_num") + 12 - len(str(f"{batch_idx + 1}/{len(data_loader)}"))
        GPU_len = len("GPU Mem") + 12 - len(str(f"{gpu_used:.2f} MB"))
        Loss_len = len("Loss") + 12 - len(str(f"{loss.item():.8f}"))
        LR_len = len("LR") + 12 - len(str(f"{lr:.8f}"))

        # 使用 \r 在同一行更新输出
        print(f"\r{epoch + 1}/{train_epoch}{' ' * Epoch_len}"
              f"{batch_idx + 1}/{len(data_loader)}{' ' * batch_len}" 
              f"{gpu_used:.2f} MB{' ' * GPU_len}"
              f"{loss.item():.8f}{' ' * Loss_len}"
              f"{lr:.8f}{' ' * LR_len}"
              f"{imgs.shape[2]}", end='', flush=True)

    epoch_mean_loss = epoch_loss / len(data_loader)
    # 计算平均一个 epoch 内的 loss，仅用于反馈信息，backward 在上面已经进行了

    # 每个epoch结束后打印一次
    print(f"{LogColor.GREEN}")
    time.sleep(1)  # 加一点延迟，防止输出闪烁过快

    return epoch_mean_loss



#############################################
# evaluate 流程
#############################################

def evaluate(model, data_loader, device, num_classes):
    '''
    eval 过程
    
    Args:
        model: nn.Module 类型，自定义的网络模型
        data_loader: utils.data.DataLoader 类型，传入自定义的 dataloader 类
        device: torch.device 类型，使用设备的索引
        num_classes: 包含背景类别的总类别数
    Return:
        metrics: 各类评估指标数据
    '''

    model.eval()
    '''.eval .train 只影响两层
    1. BatchNorm
    train：用当前 batch 的均值/方差做归一化，并更新全局统计量
    eval：用训练期间积累的全局均值/方差，不再更新
    2. Dropout
    train：随机丢弃神经元（防过拟合）
    eval：关闭 dropout，所有神经元参与计算
    
    ps: model.eval() 不会禁用梯度计算，禁用梯度需要配合 torch.no_grad()'''

    total_pixel_acc = 0
    total_mean_acc = 0
    total_mean_iou = 0
    total_fw_iou = 0
    total_loss = 0
    num_batches = len(data_loader)
    # 初始化统计量

    with torch.no_grad():
        for batch_idx, (imgs, masks) in enumerate(data_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            loss, _ = criterion(outputs, masks, num_classes=num_classes)

            final_outputs = outputs['out']
            # 读取最终输出头的输出信息。outputs 作为顺序字典可能包含其他网络层的输出（用于制造辅助 loss）

            pixel_acc = pixel_accuracy(final_outputs, masks)
            mean_acc = mean_accuracy(final_outputs, masks, num_classes)
            mean_iou_value = mean_iou(final_outputs, masks, num_classes)    # 这里命名增加了一个 _value 是因为如果和函数 mean_iou 重名的话无法识别到函数
            fw_iou = frequency_weighted_iou(final_outputs, masks, num_classes)
            # 计算一个 batch 的结果

            total_pixel_acc += pixel_acc  
            total_mean_acc += mean_acc
            total_mean_iou += mean_iou_value
            total_fw_iou += fw_iou
            total_loss += loss.item()
            # 累计每个 batch 的结果

            # 打印标题（每个epoch开始时打印一次）
            if batch_idx == 0:  # 只在第一个 batch 打印标题
                epoch_len = len("Epoch") + 12
                data_num_len = len("data_num") - len("data_num") + 12
                Pixelacc_len = len("GPU Mem") - len("Pixelacc") + 12
                Meanacc_len = len("Loss") - len("Meanacc") + 12
                Meaniou_len = len("LR") - len("Meaniou") + 12

                print(f"{' ' * epoch_len}"
                      f"{LogColor.RED}data_num{LogColor.RESET}{' ' * data_num_len}"
                      f"{LogColor.RED}Pixelacc{LogColor.RESET}{' ' * Pixelacc_len}"
                      f"{LogColor.RED}Meanacc{LogColor.RESET}{' ' * Meanacc_len}"
                      f"{LogColor.RED}Meaniou{LogColor.RESET}{' ' * Meaniou_len}"
                      f"{LogColor.RED}Fwiou{LogColor.RESET}")
    
    # batch 循环结束
    avg_pixel_acc = total_pixel_acc / num_batches
    avg_mean_acc = total_mean_acc / num_batches
    avg_mean_iou = total_mean_iou / num_batches
    avg_fw_iou = total_fw_iou / num_batches
    avg_loss = total_loss / num_batches
    # 计算各指标平均值

    metrics = {
        'Pixel Accuracy': avg_pixel_acc,
        'Mean Accuracy': avg_mean_acc,
        'Mean IoU': avg_mean_iou,
        'Frequency Weighted IoU': avg_fw_iou,
        'Loss': avg_loss
    }
    # 将结果保存到字典中

    epoch_len = len("Epoch") + 12
    batch_len = data_num_len + len("data_num") - len(str(f"{batch_idx + 1}/{len(data_loader)}"))
    avg_pixel_acc_len = Pixelacc_len + len("Pixelacc") - len(str(f"{avg_pixel_acc:.2f}"))
    avg_mean_acc_len = Meanacc_len + len("Meanacc") - len(str(f"{avg_mean_acc:.2f}"))
    avg_Mean_iou_len = Meaniou_len + len("Meaniou") - len(str(f"{avg_mean_iou:.2f}"))

    # 使用 \r 在同一行更新输出
    print(f"{' ' * (epoch_len)}"
          f"{batch_idx + 1}/{len(data_loader)}{' ' * batch_len}"
          f"{avg_pixel_acc:.2f}{' ' * avg_pixel_acc_len}"
          f"{avg_mean_acc:.2f}{' ' * avg_mean_acc_len}"
          f"{avg_mean_iou:.2f}{' ' * avg_Mean_iou_len}"
          f"{avg_fw_iou:.2f}", end='', flush=True)
    print(f"\n{LogColor.GREEN}")
    time.sleep(1)  # 加一点延迟，防止输出闪烁过快

    return metrics



#############################################
# 自定义 lr 调度器
#############################################

def create_lr_scheduler(optimizer, num_step, epochs,
                        warmup=True, warmup_epochs=1, warmup_factor=1e-3):
    '''
    Args:
        optimizer:	torch.optim.Optimizer	优化器，调度器会直接修改其中的学习率
        num_step:	int	每个 epoch 的 batch 数（即 len(data_loader)）
        epochs:	int	总训练 epoch 数
        warmup: bool 是否启用 warmup，默认 True
        warmup_epochs:	int	warmup 持续的 epoch 数，默认 1
        warmup_factor:	float	warmup 起始的学习率倍率，默认 1e-3（即从 0.001 × base_lr 开始）
    Return:
        lr_scheduler: torch.optim.lr_scheduler.LambdaLR  返回一个LambdaLR调度器，使用上述定义的学习率更新函数
    '''
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0
    

    def f(x):
        '''
        torch.optim.lr_scheduler.LambdaLR 需要接受一个函数作为参数，所以内部再创建一个函数。用于实现自定义的 lr 调度器方法
        这是 Python 的**闭包（Closure）**机制：内部函数 f 可以"捕获"外层函数的局部变量，即使 create_lr_scheduler 已经返回，f 仍然能访问这些变量

        torch.optim.lr_scheduler.LambdaLR 每次调用的时候，会将当前累计步数作为参数传入 f，也就是现在的 x

        Args:
            x: 当前累计步数
        Return:
            lr : float, 返回的学习率
        '''
        warmup_steps = warmup_epochs * num_step
        if warmup and x <= warmup_steps:
            alpha = float(x) / warmup_steps
            return warmup_factor * (1 - alpha) + alpha
            # 在warmup阶段，学习率从warmup_factor增加到1
        else:
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9
            # warmup结束后，学习率从1衰减到0
    
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
    # 创建 lr_scheduler
    return lr_scheduler