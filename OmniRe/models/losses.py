import numpy as np
from typing import Literal, Union

import torch
import torch.nn.functional as F
from torch import autograd, nn, Tensor

from pathlib import Path

def reduce(
    loss: Union[torch.Tensor, np.ndarray], 
    mask: Union[torch.Tensor, np.ndarray] = None, 
    reduction: Literal['mean', 'mean_in_mask', 'sum', 'max', 'min', 'none']='mean'):

    if mask is not None:
        if mask.dim() == loss.dim() - 1:
            mask = mask.view(*loss.shape[:-1], 1).expand_as(loss)
        assert loss.dim() == mask.dim(), f"Expects loss.dim={loss.dim()} to be equal to mask.dim()={mask.dim()}"
    
    if reduction == 'mean':
        return loss.mean() if mask is None else (loss * mask).mean()
    elif reduction == 'mean_in_mask':
        return loss.mean() if mask is None else (loss * mask).sum() / mask.sum().clip(1e-5)
    elif reduction == 'sum':
        return loss.sum() if mask is None else (loss * mask).sum()
    elif reduction == 'max':
        return loss.max() if mask is None else loss[mask].max()
    elif reduction == 'min':
        return loss.min() if mask is None else loss[mask].min()
    elif reduction == 'none':
        return loss if mask is None else loss * mask
    else:
        raise RuntimeError(f"Invalid reduction={reduction}")

class SafeBCE(autograd.Function):
    """ Perform clipped BCE without disgarding gradients (preserve clipped gradients)
        This function is equivalent to torch.clip(x, limit), 1-limit) before BCE, 
        BUT with grad existing on those clipped values.
        
    NOTE: pytorch original BCELoss implementation is equivalent to limit = np.exp(-100) here.
        see doc https://pytorch.org/docs/stable/generated/torch.nn.BCELoss.html
    """
    @staticmethod
    def forward(ctx, x, y, limit):
        assert (torch.where(y!=1, y+1, y)==1).all(), u'target must all be {0,1}'
        ln_limit = ctx.ln_limit = np.log(limit)
        # ctx.clip_grad = clip_grad
        
        # NOTE: for example, torch.log(1-torch.tensor([1.000001])) = nan
        x = torch.clip(x, 0, 1)
        y = torch.clip(y, 0, 1)
        ctx.save_for_backward(x, y)
        return -torch.where(y==0, torch.log(1-x).clamp_min_(ln_limit), torch.log(x).clamp_min_(ln_limit))
        # return -(y * torch.log(x).clamp_min_(ln_limit) + (1-y)*torch.log(1-x).clamp_min_(ln_limit))
    
    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        ln_limit = ctx.ln_limit
        
        # NOTE: for y==0, do not clip small x; for y==1, do not clip small (1-x)
        limit = np.exp(ln_limit)
        # x = torch.clip(x, eclip, 1-eclip)
        x = torch.where(y==0, torch.clip(x, 0, 1-limit), torch.clip(x, limit, 1))
        
        grad_x = grad_y = None
        if ctx.needs_input_grad[0]:
            # ttt = torch.where(y==0, 1/(1-x), -1/x) * grad_output * (~(x==y))
            # with open('grad.txt', 'a') as fp:
            #     fp.write(f"{ttt.min().item():.05f}, {ttt.max().item():.05f}\n")
            # NOTE: " * (~(x==y))" so that those already match will not generate gradients.
            grad_x = torch.where(y==0, 1/(1-x), -1/x) * grad_output * (~(x==y))
            # grad_x = ( (1-y)/(1-x) - y/x ) * grad_output
        if ctx.needs_input_grad[1]:
            grad_y = (torch.log(1-x) - torch.log(x)) * grad_output * (~(x==y))
        #---- x, y, limit
        return grad_x, grad_y, None

def safe_binary_cross_entropy(input: torch.Tensor, target: torch.Tensor, limit: float = 0.1, reduction="mean") -> torch.Tensor:
    loss = SafeBCE.apply(input, target, limit)
    return reduce(loss, None, reduction=reduction)

def binary_cross_entropy(input: torch.Tensor, target: torch.Tensor, reduction="mean") -> torch.Tensor:
    loss = F.binary_cross_entropy(input, target, reduction="none")
    return reduce(loss, None, reduction=reduction)

def normalize_depth(depth: Tensor, max_depth: float = 80.0):
    return torch.clamp(depth / max_depth, 0.0, 1.0)

def safe_normalize_depth(depth: Tensor, max_depth: float = 80.0):
    return torch.clamp(depth / max_depth, 1e-06, 1.0)

class DepthLoss(nn.Module):
    def __init__(
        self,
        loss_type: Literal["l1", "l2", "smooth_l1"] = "l2",
        normalize: bool = True,
        use_inverse_depth: bool = False,
        depth_error_percentile: float = None,
        upper_bound: float = 80,
        reduction: Literal["mean_on_hit", "mean_on_hw", "sum", "none"] = "mean_on_hit",
    ):
        super().__init__()
        self.loss_type = loss_type
        self.normalize = normalize
        self.use_inverse_depth = use_inverse_depth
        self.upper_bound = upper_bound
        self.depth_error_percentile = depth_error_percentile
        self.reduction = reduction

    def _compute_depth_loss(
        self,
        pred_depth: Tensor,
        gt_depth: Tensor,
        max_depth: float = 80,
        hit_mask: Tensor = None,
    ):
        pred_depth = pred_depth.squeeze()
        gt_depth = gt_depth.squeeze()
        if hit_mask is not None:
            pred_depth = pred_depth * hit_mask
            gt_depth = gt_depth * hit_mask
        
        # cal valid mask to make sure gt_depth is valid
        valid_mask = (gt_depth > 0.01) & (gt_depth < max_depth) & (pred_depth > 0.0001)
        
        # normalize depth to (0, 1)
        if self.normalize:
            pred_depth = safe_normalize_depth(pred_depth[valid_mask], max_depth=max_depth)
            gt_depth = safe_normalize_depth(gt_depth[valid_mask], max_depth=max_depth)
        else:
            pred_depth = pred_depth[valid_mask]
            gt_depth = gt_depth[valid_mask]
        
        # inverse the depth map (0, 1) -> (1, +inf)
        if self.use_inverse_depth:
            pred_depth = 1./pred_depth
            gt_depth = 1./gt_depth
            
        # cal loss
        if self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred_depth, gt_depth, reduction="none")
        elif self.loss_type == "l1":
            return F.l1_loss(pred_depth, gt_depth, reduction="none")
        elif self.loss_type == "l2":
            return F.mse_loss(pred_depth, gt_depth, reduction="none")
        else:
            raise NotImplementedError(f"Unknown loss type: {self.loss_type}")

    def __call__(
        self,
        pred_depth: Tensor,
        gt_depth: Tensor,
        hit_mask: Tensor = None,
    ):
        depth_error = self._compute_depth_loss(pred_depth, gt_depth, self.upper_bound, hit_mask)
        if self.depth_error_percentile is not None:
            # to avoid outliers. not used for now
            depth_error = depth_error.flatten()
            depth_error = depth_error[
                depth_error.argsort()[
                    : int(len(depth_error) * self.depth_error_percentile)
                ]
            ]
        
        if self.reduction == "sum":
            depth_error = depth_error.sum()
        elif self.reduction == "none":
            depth_error = depth_error
        elif self.reduction == "mean_on_hit":
            depth_error = depth_error.mean()
        elif self.reduction == "mean_on_hw":
            n = gt_depth.shape[0]*gt_depth.shape[1]
            depth_error = depth_error.sum() / n
        else:
            raise NotImplementedError(f"Unknown reduction method: {self.reduction}")

        return depth_error
    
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

from pytorch_msssim import SSIM

class BBoxSSIMLoss:
    def __init__(self, source_path, window_size=9, conf_thres=0.5, device='cuda'):
        self.window_size = window_size
        self.conf_thres = conf_thres
        self.gt_bboxes = _input_gt_bbox(source_path)
        self.device = device
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3, win_size=7).to(self.device)

    def get_bbox_ssim_loss(self, re_img, gt_img, frame_name):
        gt_boxes = self.gt_bboxes.get(frame_name, [])
        H, W = re_img.shape[-2:]
        gt_boxes = denormalize_yolo_bboxes(gt_boxes, H, W)

        if len(gt_boxes) == 0:
            return (re_img * 0).sum()

        losses = []
        for bbox in gt_boxes:
            x1, y1, x2, y2 = map(int, bbox)
            crop1 = re_img[..., y1:y2, x1:x2]
            crop2 = gt_img[..., y1:y2, x1:x2]

            if crop2.size(-1) < self.window_size or crop2.size(-2) < self.window_size:
                continue

            ssim_val = self.ssim(crop1, crop2)
            losses.append(1 - ssim_val)

        if len(losses) == 0:
            return (re_img * 0).sum()

        return torch.stack(losses).mean()
