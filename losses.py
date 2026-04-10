import torch
import torch.nn as nn
import torch.nn.functional as F

class NCELoss(nn.Module):
    """Normalized Cross-Entropy Loss"""
    def __init__(self, num_classes=10):
        super(NCELoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, labels):
        # calc log probabilities
        log_probs = F.log_softmax(logits, dim=1)
        
        # Standard Cross Entropy
        label_one_hot = F.one_hot(labels, self.num_classes).float()
        ce_loss = -1 * torch.sum(label_one_hot * log_probs, dim=1)
        
        # normalization term (sum of log probabilities of all classes)
        normalizer = -1 * torch.sum(log_probs, dim=1)
        
        return torch.mean(ce_loss / normalizer)

class MAELoss(nn.Module):
    """Mean Absolute Error Loss (Acts as the Passive Loss)"""
    def __init__(self, num_classes=10):
        super(MAELoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, labels):
        probs = F.softmax(logits, dim=1)
        label_one_hot = F.one_hot(labels, self.num_classes).float()
        
        # MAE is robust to noise but can underfit
        loss = 1.0 - torch.sum(label_one_hot * probs, dim=1)
        return torch.mean(loss)

class ActivePassiveLoss(nn.Module):

    def __init__(self, alpha=1.0, beta=1.0, num_classes=10):
        super(ActivePassiveLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.active_loss = NCELoss(num_classes)
        self.passive_loss = MAELoss(num_classes)

    def forward(self, logits, labels):
        loss1 = self.active_loss(logits, labels)
        loss2 = self.passive_loss(logits, labels)
        return (self.alpha * loss1) + (self.beta * loss2)