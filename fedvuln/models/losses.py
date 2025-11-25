import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-label Focal Loss for addressing severe class imbalance.
    
    Implements focal loss as described in Lin et al. (2017), adapted for multi-label
    vulnerability detection. The focusing parameter gamma down-weights easy examples,
    allowing the model to focus on hard misclassified cases.
    
    Loss formula:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    where:
        p_t = p if y=1, else 1-p (predicted probability for true class)
        alpha_t = class weight for balancing
        gamma = focusing parameter (default: 2.0)
    """
    
    def __init__(self, alpha: torch.Tensor = None, gamma: float = 2.0, 
                 reduction: str = 'mean'):
        """
        Args:
            alpha: Class weights [num_classes] for balancing. If None, use uniform.
            gamma: Focusing parameter. Higher values down-weight easy examples more.
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Logits [batch_size, num_classes]
            targets: Binary labels [batch_size, num_classes] or [batch_size] for single-label
            
        Returns:
            Focal loss value
        """
        if len(targets.shape) == 1:
            targets = F.one_hot(targets, num_classes=inputs.size(-1)).float()
        
        probs = torch.sigmoid(inputs)
        
        p_t = probs * targets + (1 - probs) * (1 - targets)
        
        focal_weight = (1 - p_t) ** self.gamma
        
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        
        focal_loss = focal_weight * bce_loss
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

