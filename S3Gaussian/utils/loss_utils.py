#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import numpy as np
from sklearn.cluster import DBSCAN
from torch import Tensor
from pathlib import Path

### depth loss ###
def normalize_depth(depth: Tensor, max_depth: float = 80.0):
    return torch.clamp(depth / max_depth, 0.0, 1.0)

def compute_depth(
    loss_type,
    pred_depth: Tensor,
    gt_depth: Tensor,
    max_depth: float = 80,
):
    pred_depth = pred_depth.squeeze()
    gt_depth = gt_depth.squeeze()
    valid_mask = (gt_depth > 0.01) & (gt_depth < max_depth)
    pred_depth = normalize_depth(pred_depth[valid_mask], max_depth=max_depth)
    gt_depth = normalize_depth(gt_depth[valid_mask], max_depth=max_depth)
    if loss_type == "smooth_l1":
        loss =  F.smooth_l1_loss(pred_depth, gt_depth, reduction="none")
        return loss.mean()
    elif loss_type == "l1":
        loss = F.l1_loss(pred_depth, gt_depth, reduction="none")
        return loss.mean()
    elif loss_type == "l2":
        loss = F.mse_loss(pred_depth, gt_depth, reduction="none")
        return loss.mean()
    else:
        raise NotImplementedError(f"Unknown loss type: {loss_type}")

def l1_loss_withmask(network_output, gt, mask):
    return torch.abs((network_output - gt) * mask).mean()

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def print_info(x, name='x'):
    check_nan(x, x.grad, name=name)

def check_nan(x, grad, name='x'):
    # check nan for single tensor
    if torch.isnan(x).any():
        print(f"\n{name} has nan")
    else:
        print(f"\n{name} norm: {torch.norm(x)}")
    # grad
    if grad is None:
        print(f"{name} has no grad")
    else:
        if torch.isnan(grad).any():
            print(f"{name} has nan grad")
        else:
            print(f"{name} grad-norm: {torch.norm(grad)}")

def has_hook(x):
    if x._backward_hooks is None:
        return False
    else:
        return len(x._backward_hooks) > 0

def register_grad_hook(x, name='x'):
    #def hook(grad):
    #    print(f"attr {name} grad-norm: {torch.norm(grad)}")
    hook = lambda grad: check_nan(x, grad, name=name)
    # 检查是否已经注册过 hook
    if not has_hook(x):
        #print(f"attr {name} has registered hook")
        handle = x.register_hook(hook)
        # handle.remove() # 用于移除 hook

def check_gs_nan(gaussian):
    # check nan for gaussian
    for group in gaussian.optimizer.param_groups:
        # check nan
        for p in group["params"]:
            # value
            if torch.isnan(p).any():
                print(f"\nattr {group['name']} has nan grad")
                #continue
            else:
                print(f"\nattr {group['name']} norm: {torch.norm(p)}")
            # grad
            if p.grad is None:
                print(f"attr {group['name']} has no grad")
            else:
                if torch.isnan(p.grad).any():
                    print(f"attr {group['name']} has nan grad")
                    #continue
                else:
                    #print(f"attr {group['name']} is normal")     
                    #print(f"\nattr {group['name']} is normal, norm: {torch.norm(p)}, grad-norm: {torch.norm(p.grad)}")  
                    print(f"attr {group['name']} grad-norm: {torch.norm(p.grad)}")             
    print(" --------------- check nan done --------------- ") 

def denormalize_yolo_bboxes(gt_boxes, H, W):
    if len(gt_boxes) == 0:
        return np.zeros((0,4), dtype=np.float32)

    gt_boxes = np.array(gt_boxes, dtype=np.float32)
    x_center = gt_boxes[:,0] * W
    y_center = gt_boxes[:,1] * H
    w = gt_boxes[:,2] * W
    h = gt_boxes[:,3] * H

    x1 = x_center - w/2
    y1 = y_center - h/2
    x2 = x_center + w/2
    y2 = y_center + h/2

    return np.stack([x1, y1, x2, y2], axis=1)

def _input_gt_bbox(source_path):
    gt_bboxes_path = Path(source_path).joinpath("bboxes", "labels")
    gt_bboxes = {}
    for txt_file in gt_bboxes_path.glob("*.txt"):
        gt_bboxes[txt_file.stem] = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    x1, y1, x2, y2 = map(float, parts[1:5])
                    gt_bboxes[txt_file.stem].append([x1, y1, x2, y2])
    return gt_bboxes

from ultralytics import YOLO

class YOLOCIoUPerceptionLoss:
    def __init__(self, source_path, model_path='yolov8s.pt', conf_threshold=0.5, device='cuda', lambda_perception=0.001):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.device = device
        self.lambda_perception = lambda_perception
        self.gt_bboxes = _input_gt_bbox(source_path)
        

    def _run_model(self, img):
        img_clamped = torch.clamp(img, 0.0, 1.0)
        with torch.no_grad():
            results = self.model(img_clamped, conf=self.conf_threshold, verbose=False)
        boxes_list, scores_list = [], []
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()  # [N,4]
            scores = r.boxes.conf.cpu().numpy()  # [N]
            mask = scores >= self.conf_threshold
            boxes_list.append(boxes[mask])
            scores_list.append(scores[mask])
        if len(boxes_list) == 0 or boxes_list[0].size == 0:
            return np.zeros((0,4)), np.zeros((0,))
        boxes = np.concatenate(boxes_list, axis=0)
        scores = np.concatenate(scores_list, axis=0)
        return boxes, scores

    @staticmethod
    def ciou_loss(pred_boxes, gt_boxes, eps=1e-7):
        if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
            return torch.tensor(0.0, device='cuda')

        pred = torch.tensor(pred_boxes, dtype=torch.float32, device='cuda')
        gt = torch.tensor(gt_boxes, dtype=torch.float32, device='cuda')

        pred_w = pred[:,2]-pred[:,0]
        pred_h = pred[:,3]-pred[:,1]
        gt_w = gt[:,2]-gt[:,0]
        gt_h = gt[:,3]-gt[:,1]

        pred_cx = (pred[:,0]+pred[:,2])/2
        pred_cy = (pred[:,1]+pred[:,3])/2
        gt_cx = (gt[:,0]+gt[:,2])/2
        gt_cy = (gt[:,1]+gt[:,3])/2

        inter_x1 = torch.max(pred[:,0], gt[:,0])
        inter_y1 = torch.max(pred[:,1], gt[:,1])
        inter_x2 = torch.min(pred[:,2], gt[:,2])
        inter_y2 = torch.min(pred[:,3], gt[:,3])
        inter_w = (inter_x2 - inter_x1).clamp(0)
        inter_h = (inter_y2 - inter_y1).clamp(0)
        inter_area = inter_w * inter_h

        union_area = pred_w*pred_h + gt_w*gt_h - inter_area
        iou = inter_area / (union_area + eps)

        c_x1 = torch.min(pred[:,0], gt[:,0])
        c_y1 = torch.min(pred[:,1], gt[:,1])
        c_x2 = torch.max(pred[:,2], gt[:,2])
        c_y2 = torch.max(pred[:,3], gt[:,3])
        c_diag = (c_x2-c_x1)**2 + (c_y2-c_y1)**2

        rho2 = (pred_cx-gt_cx)**2 + (pred_cy-gt_cy)**2

        v = (4 / (np.pi**2)) * torch.pow(torch.atan(gt_w/(gt_h+eps)) - torch.atan(pred_w/(pred_h+eps)), 2)
        alpha = v / (1 - iou + v + eps)

        ciou = iou - rho2/(c_diag+eps) - alpha*v
        return (1 - ciou).mean()

    def get_perception_loss(self, rec_image, frame_name):
        rec_boxes, rec_scores = self._run_model(rec_image)
        gt_boxes = self.gt_bboxes.get(frame_name, [])
        H, W = rec_image.shape[-2:]
        gt_boxes = denormalize_yolo_bboxes(gt_boxes, H, W)

        max_boxes = min(len(rec_boxes), len(gt_boxes), 10)
        if max_boxes == 0:
            return torch.tensor(0.0, device=self.device)

        rec_boxes = rec_boxes[:max_boxes]
        gt_boxes = gt_boxes[:max_boxes]

        loss = self.ciou_loss(rec_boxes, gt_boxes)
        return self.lambda_perception * loss
    

class BBoxSSIMLoss:
    def __init__(self, source_path, window_size=9, conf_thres=0.5):
        self.window_size = window_size
        self.conf_thres = conf_thres
        self.gt_bboxes = _input_gt_bbox(source_path)

    def get_bbox_ssim_loss(self, re_img, gt_img, frame_name):
        """
        re_img, gt_img: (1, C, H, W), range [0,1]
        return: scalar loss
        """


        gt_boxes = self.gt_bboxes.get(frame_name, [])
        H, W = re_img.shape[-2:]
        gt_boxes = denormalize_yolo_bboxes(gt_boxes, H, W)

        # bboxes = []
        # for r in gt_boxes:
        #     for box in r.boxes.xyxy:  # [x1, y1, x2, y2]
        #         bboxes.append(box.tolist())

        if len(gt_boxes) == 0:
            return (re_img * 0).sum()

        losses = []
        for bbox in gt_boxes:
            x1, y1, x2, y2 = map(int, bbox)
            crop1 = re_img[..., y1:y2, x1:x2]
            crop2 = gt_img[..., y1:y2, x1:x2]

            if crop2.size(-1) < self.window_size or crop2.size(-2) < self.window_size:
                continue

            ssim_val = ssim(crop1, crop2, window_size=self.window_size, size_average=True)
            losses.append(1 - ssim_val)

        if len(losses) == 0:
            return (re_img * 0).sum()

        return torch.stack(losses).mean()
