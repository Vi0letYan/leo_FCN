#!/bin/bash

python train.py \
    --exp-name pretrained \
    --data-path /home/leo/self_learning/FCN_learning/datasets/VOC2012 \
    --pre-weights /home/leo/self_learning/FCN_learning/pre_trained/weights/fcn_resnet50_coco.pth \
    --lr-backbone 0.1 \
    --lr-head 0.1 \
    --num-classes 21 \
    --batch-size 12 \
    --epochs 50 \
    --num-workers 20 \
    --amp \

sleep 30

python train.py \
    --exp-name pretrained \
    --data-path /home/leo/self_learning/FCN_learning/datasets/VOC2012 \
    --pre-weights /home/leo/self_learning/FCN_learning/pre_trained/weights/fcn_resnet50_coco.pth \
    --transforms \
    --lr-backbone 0.1 \
    --lr-head 0.1 \
    --num-classes 21 \
    --batch-size 12 \
    --epochs 50 \
    --num-workers 20 \
    --amp \

sleep 30

python train.py \
    --exp-name pretrained \
    --data-path /home/leo/self_learning/FCN_learning/datasets/VOC2012 \
    --pre-weights /home/leo/self_learning/FCN_learning/pre_trained/weights/fcn_resnet50_coco.pth \
    --transforms \
    --dynamic-bg-weight \
    --lr-backbone 0.1 \
    --lr-head 0.1 \
    --num-classes 21 \
    --batch-size 12 \
    --epochs 50 \
    --num-workers 20 \
    --amp \

sleep 30

python train.py \
    --exp-name pretrained \
    --data-path /home/leo/self_learning/FCN_learning/datasets/VOC2012 \
    --pre-weights /home/leo/self_learning/FCN_learning/pre_trained/weights/fcn_resnet50_coco.pth \
    --transforms \
    --dynamic-bg-weight \
    --zero-init-residual \
    --lr-backbone 0.1 \
    --lr-head 0.1 \
    --num-classes 21 \
    --batch-size 12 \
    --epochs 50 \
    --num-workers 20 \
    --amp \