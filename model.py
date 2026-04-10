import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet18(num_classes=10):
    # weights randomly initialized, 18 layer deep residual netwrok
    model = models.resnet18(weights=None)
    
    # modify the first convolution layer to better handle cifar-10 32x32 images
    # default ResNet expects 224x224 images, remove the large stride and pool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # batchnorm layer makes bias redundant
    model.maxpool = nn.Identity() #dont reduce 
    
    # modify the final fully connected layer for 10 classes
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model