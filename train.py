###############################
# 代码描述: train 主程序
# 作者: Leo
# 创建时间: 2026/06/09 19:41:46
###############################


import os
import time
import datetime

import torch
import subprocess

from models.base_pre_model.fcn import FCN_ResNet50
from utils.engine import train_one_epoch, evaluate, create_lr_scheduler
from utils.dataset import VOCData
from utils.create_exp_folder import create_exp_folder
from utils.plot_results import plot_training_curves
from utils.segmentation_transforms import get_transform



#############################################
# 辅助函数
#############################################

def get_gpu_usage():
    result = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,nounits,noheader'],
        encoding='utf-8'
    )
    # 输出类似： '1203, 6144\n'
    used, _= map(int, result.strip().split(','))

    return used


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="pytorch fcn training")
    parser.add_argument("--data-path", default="VOCdevkit", help="VOCdevkit root")
    parser.add_argument("--pre-weights", default=None, help="backbone 预训练模型路径")
    # parser.add_argument("--transforms", default=True, type=bool,  help="数据增强开启")
    '''这种 bool 类型作为开关是十分错误的
    argparse 从命令行拿到的永远是字符串，type=int 意思是调用 int() 把字符串转成整数，type=bool 意思是调用 bool() 把字符串转换
    只有 bool("") 是 False ，其他传入任何非空字符串都返回 True'''
    parser.add_argument("--transforms", action="store_true",  help="数据增强开启")
    '''action="store_true" 才是真正的开关参数，存在则为 true，不存在则为 false'''
    parser.add_argument("--num-classes", default=21, type=int, help='类别数量，包含背景')
    parser.add_argument("--dynamic-bg-weight", action="store_true", help='是否开启背景动态权重')
    parser.add_argument("--zero-init-residual", action="store_true", help='最后一个残差链接使用全0初始化，最大化 pre trian 的效果')
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("--batch-size", default=10, type=int)
    parser.add_argument("--epochs", default=50, type=int, metavar="N", help="number of total epochs to train")
    parser.add_argument("--num-workers", default=0, type=int, metavar="N", help="number of data loading workers (default: 0, meaning data loading runs in main process)")
    parser.add_argument('--lr-backbone', default=0.01, type=float, help='initial learning rate')
    parser.add_argument('--lr-head', default=0.01, type=float, help='initial learning rate')
    parser.add_argument('--lr', default=0.01, type=float, help='全局其他层（这里没有了）initial learning rate')
    parser.add_argument('--warmup-ratio', default=0.05, type=float, help='warmup 相对于整个 epochs 的比例')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M', help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')
    # dest 是额外指定变量名称，args.weight_decay 为其使用变量名
    parser.add_argument("--amp", action="store_true", help="Use torch.cuda.amp for mixed precision training")
    # amp 关闭后需要 15.55 GiB 显存，无法训练。开启后只使用 12.9 GiB
    parser.add_argument('--exp-name', default='', help='实验路径名称前缀')

    args = parser.parse_args()

    include_keys = {'num_classes', 'lr_backbone', 'lr_head', 'dynamic_bg_weight', 'transforms', 'zero_init_residual'}
    param_name = "_".join(
        f"{k}-{v}" 
        for k, v in sorted(vars(args).items()) 
        if k in include_keys
    )

    args.exp_name = args.exp_name + '_' + param_name

    return args



#############################################
# train 主流程
#############################################

def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    # 定义需要使用的设备
    
    exp_folder, weights_folder = create_exp_folder(exp_name=args.exp_name)
    # 创建训练保存路径

    if args.transforms:
        train_transforms = get_transform(train=True)
        val_transforms = get_transform(train=False)
    else:
        train_transforms, val_transforms = None, None


    train_dataset = VOCData(args.data_path, txt_name='train.txt', transforms=train_transforms)
    val_dataset = VOCData(args.data_path, txt_name='val.txt', transforms=val_transforms)
    # 读取自定义数据

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch_size,
                                               num_workers=args.num_workers,
                                               shuffle=True,
                                               pin_memory=True, # 加速数据加载
                                               collate_fn=train_dataset.collate_fn  # 自定义的合并 batch 方式
                                               )
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=args.batch_size,
                                             num_workers=args.num_workers,
                                             shuffle=True,
                                             pin_memory=True, # 加速数据加载
                                             collate_fn=train_dataset.collate_fn  # 自定义的合并 batch 方式
                                             )
    # 加载数据集到 dataloader

    model = FCN_ResNet50(num_classes=args.num_classes, pretrain_backbone_path=args.pre_weights, zero_init_residual=args.zero_init_residual)
    model.to(device)
    # 创建网络模型

    params_to_optimize = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], 'lr': args.lr_backbone},
        {"params": [p for p in model.head.parameters() if p.requires_grad], 'lr': args.lr_head}
    ]
    '''这是一个列表，包含两个字典，每个字典有一个 "params" 键，一个 lr 键
    model.backbone.parameters() — 迭代 backbone 中所有参数（权重、偏置等）
    p.requires_grad — 过滤条件，只保留需要计算梯度的参数（即需要训练的参数）
    
    等价于：
    params_to_optimize = [
        {"params": [...backbone参数...], "lr": 0.00001},   # backbone 用较小学习率（微调）从 0 开始的话则不需要较小
        {"params": [...hear参数...], "lr": 0.001},    # hear 用较大学习率（新训练）
    ]'''

    optimizer = torch.optim.SGD(params_to_optimize,
                                lr=args.lr, # 全局 lr 参数
                                momentum=args.momentum, # 积累历史梯度方向，加速收敛并减少震荡。0.9 表示保留 90% 的上一步方向
                                weight_decay=args.weight_decay  # 每次更新时让权重略微缩小，等价于 L2 正则化，防止过拟合
                                )
    # 创建优化器

    scaler = torch.cuda.amp.GradScaler() if args.amp else None
    '''根据 args 创建 amp 自动混合精度训练

    默认情况下，模型参数和计算都用 FP32（32位浮点数）。AMP 将部分运算自动切换为 FP16（16位浮点数），带来两个好处：
    省显存：FP16 占一半内存，可以用更大的 batch size
    加速计算：GPU 的 FP16 算力通常是 FP32 的 2 倍以上'''

    warmup_epochs = args.epochs * args.warmup_ratio
    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs,
                                       warmup=True, warmup_epochs=warmup_epochs)
    # 创建 lr 学习率调度器

    best_acc = 0.0  # 最优准确率初始化为0，用于判定最佳模型
    best_model_path = os.path.join(weights_folder, f"best_model_{args.num_classes}.pth")  # 最优模型保存路径
    last_model_path = os.path.join(weights_folder, f"last_model_{args.num_classes}.pth")  # 最后一轮模型保存路径
    # 准备模型保存路径

    train_losses = []
    val_losses = []
    val_metrics_history = []
    # 初始化指标、loss 参数

    start_time = time.time()
    # 记录训练开始时间

    for epoch in range(args.epochs):
        gpu_used = get_gpu_usage()
        
        loss = train_one_epoch(model, optimizer, train_loader,
                               device, epoch, args.epochs,
                               gpu_used, lr_scheduler, scaler,
                               args.num_classes, args.dynamic_bg_weight)
        # 训练一个 epoch

        train_losses.append(loss)
        # 记录 epoch_mean_loss

        metrics = evaluate(model, val_loader, device,
                           args.num_classes)
        # 一个 epoch 结束后自动衔接一次 eval

        val_losses.append(metrics['Loss'])
        val_metrics_history.append(metrics)

        
        current_acc = float(metrics['Mean Accuracy'])
        # 以 类别平均像素准确率 判定最佳模型
        if current_acc > best_acc:
            best_acc = current_acc
            torch.save(model.state_dict(), best_model_path) # 保存最佳模型
        torch.save(model.state_dict(), last_model_path) # 保存最后模型

        plot_training_curves(train_losses, val_losses, val_metrics_history, exp_folder)
        # 绘制图像


    total_time = time.time() - start_time   # 计算训练时长
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("training time {}".format(total_time_str))



if __name__ == '__main__':
    args = parse_args()
    train(args)