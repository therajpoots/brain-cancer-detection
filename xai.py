import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for PyTorch models.
    Compatible with newer PyTorch versions by checking for register_full_backward_hook.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks for forward and backward passes
        self.forward_hook = self.target_layer.register_forward_hook(self.save_activation)
        if hasattr(self.target_layer, 'register_full_backward_hook'):
            self.backward_hook = self.target_layer.register_full_backward_hook(self.save_gradient)
        else:
            self.backward_hook = self.target_layer.register_backward_hook(self.save_gradient)
            
    def save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple; we take the first element
        self.gradients = grad_output[0].detach()
        
    def generate_heatmap(self, input_tensor, class_idx=0):
        # Reset saved state
        self.gradients = None
        self.activations = None
        
        # Put model in evaluation mode
        self.model.eval()
        
        # Enable gradient tracking for backpropagation
        with torch.enable_grad():
            output = self.model(input_tensor)
            if output.shape[1] == 1:
                # Binary classification logit
                score = output[:, 0]
            else:
                score = output[:, class_idx]
                
            self.model.zero_grad()
            score.backward(retain_graph=True)
            
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM++ hooks were not triggered. Check if target_layer is correct and in the forward path.")
            
        gradients = self.gradients
        activations = self.activations
        
        # Grad-CAM++ formula implementation
        # alpha_ij_c = gradients^2 / (2 * gradients^2 + activations * gradients^3)
        grad_2 = gradients.pow(2)
        grad_3 = gradients.pow(3)
        
        # Sum of activations along spatial dimensions
        sum_act = activations.sum(dim=(2, 3), keepdim=True)
        
        alpha_numerator = grad_2
        alpha_denominator = 2.0 * grad_2 + sum_act * grad_3 + 1e-7
        alpha = alpha_numerator / alpha_denominator
        
        # Weights for activations: sum of (alpha_ij_c * ReLU(gradients))
        weights = alpha * F.relu(gradients)
        weights = weights.sum(dim=(2, 3), keepdim=True)
        
        # Weighted sum of activations
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # Apply ReLU to only keep positive features contributing to class
        
        # Upsample to the input tensor spatial size
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        # Min-Max Normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-7:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = cam - cam_min
            
        return cam

    def remove_hooks(self):
        """Clean up hooks to prevent memory leaks."""
        self.forward_hook.remove()
        self.backward_hook.remove()


class GradCAM:
    """
    Standard Grad-CAM implementation for PyTorch models.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks for forward and backward passes
        self.forward_hook = self.target_layer.register_forward_hook(self.save_activation)
        if hasattr(self.target_layer, 'register_full_backward_hook'):
            self.backward_hook = self.target_layer.register_full_backward_hook(self.save_gradient)
        else:
            self.backward_hook = self.target_layer.register_backward_hook(self.save_gradient)
            
    def save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate_heatmap(self, input_tensor, class_idx=0):
        # Reset saved state
        self.gradients = None
        self.activations = None
        
        # Put model in evaluation mode
        self.model.eval()
        
        # Enable gradient tracking for backpropagation
        with torch.enable_grad():
            output = self.model(input_tensor)
            if output.shape[1] == 1:
                # Binary classification logit
                score = output[:, 0]
            else:
                score = output[:, class_idx]
                
            self.model.zero_grad()
            score.backward(retain_graph=True)
            
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks were not triggered. Check if target_layer is correct.")
            
        gradients = self.gradients
        activations = self.activations
        
        # Standard Grad-CAM: global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted sum of activations
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # Apply ReLU to only keep positive features
        
        # Upsample to the input tensor spatial size
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        # Min-Max Normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-7:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = cam - cam_min
            
        return cam

    def remove_hooks(self):
        """Clean up hooks to prevent memory leaks."""
        self.forward_hook.remove()
        self.backward_hook.remove()


def overlay_heatmap(img, heatmap, colormap=cv2.COLORMAP_JET, alpha=0.4):
    """
    Overlay a Grad-CAM++ heatmap on top of a base image.
    img: NumPy array representing the base image (channels-last, e.g., (128,128,3)).
    heatmap: NumPy array representing the 2D heatmap in [0, 1].
    """
    # Ensure base image is in 0-255 uint8 RGB format
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        
    # Apply colormap
    heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay base image and heatmap
    overlaid = cv2.addWeighted(img, 1.0 - alpha, heatmap_colored, alpha, 0)
    return overlaid
