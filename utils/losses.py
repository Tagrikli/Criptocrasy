import torch
import torch.nn as nn


class JointLoss(nn.Module):
    def __init__(self):
        super(JointLoss, self).__init__()
        self.reg_loss = nn.SmoothL1Loss()
        self.cls_loss = nn.CrossEntropyLoss()

    def forward(self, reg_pred, reg_target, cls_pred, cls_target):
        reg_loss = self.reg_loss(reg_pred, reg_target)
        cls_loss = self.cls_loss(cls_pred, cls_target)
        total_loss = reg_loss + cls_loss
        return total_loss, reg_loss, cls_loss