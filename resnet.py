import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms, models
import torchvision.transforms.v2 as randomresize
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn.init as init
import random
from torch.optim import lr_scheduler
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

def conv3x3(in_planes, out_planes, stride= 1, groups= 1, dilation = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )

def conv1x1(in_planes, out_planes, stride= 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class basicblock(nn.Module):
  expension = 1
  def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
    super(basicblock, self).__init__()
    if norm_layer is None:
      norm_layer = nn.BatchNorm2d
    if groups != 1 or base_width != 64:
      raise ValueError('BasicBlock only supports groups=1 and base_width=64')
    self.layer1 = conv3x3(inplanes, planes, stride)
    self.bn = norm_layer(planes)
    self.relu = nn.ReLU(inplace=True)
    self.layer2 = conv3x3(planes, planes)
    self.downsample = downsample
    self.stride = stride

  def forward(self, x):
    identity = x
    out = self.layer1(x)
    out = self.bn(out)
    out = self.relu(out)
    out = self.layer2(out)
    if self.downsample is not None:
      identity = self.downsample(x)
    out += identity
    out = self.relu(out)
    return out

class bottleneck(nn.Module):
  expension = 4
  def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
    super(bottleneck, self).__init__()
    if norm_layer is None:
      norm_layer = nn.BatchNorm2d
    width = int(planes * (base_width / 64.)) * groups
    self.layer1 = conv1x1(inplanes, width)
    self.bn1 = norm_layer(width)
    self.layer2 = conv3x3(width, width, stride, groups, dilation)
    self.bn2 = norm_layer(width)
    self.layer3 = conv1x1(width, planes * self.expension)
    self.bn3 = norm_layer(planes * self.expension)
    self.relu = nn.ReLU(inplace=True)
    self.downsample = downsample
    self.stride = stride

  def forward(self, x):
    identity = x
    out = self.layer1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.layer2(out)
    out = self.bn2(out)
    out = self.relu(out)

    out = self.layer3(out)
    out = self.bn3(out)
    if self.downsample is not None:
      identity = self.downsample(x)
    out += identity
    out = self.relu(out)
    return out

class ResNet(nn.Module):
  def __init__(self, block, layers, num_classes=1000, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=None):
    super(ResNet, self).__init__()
    if norm_layer is None:
      norm_layer = nn.BatchNorm2d
    self._norm_layer = norm_layer
    self.inplanes = 64
    self.dilation = 1
    if replace_stride_with_dilation is None:
      replace_stride_with_dilation = [False, False, False]
    if len(replace_stride_with_dilation) != 3:
      raise ValueError("replace_stride_with_dilation should be None"
                      f"or a 3-element tuple, got {replace_stride_with_dilation}")
    self.groups = groups
    self.base_width = width_per_group
    self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
    self.bn1 = norm_layer(self.inplanes)
    self.relu = nn.ReLU(inplace=True)
    self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    self.layer1 = self._make_layer(block, 64, layers[0])
    self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
    self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
    self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(512*block.expension, num_classes)

    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
      elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

    if zero_init_residual:
      for m in self.modules():
        if isinstance(m, bottleneck):
          nn.init.constant_(m.bn3.weight, 0)
        elif isinstance(m, basicblock):
          nn.init.constant_(m.bn2.weight, 0)

  def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
      norm_layer = self._norm_layer
      downsample = None
      previous_dilation = self.dilation
      if dilate:
        self.dilation *= stride
        stride = 1
      if stride != 1 or self.inplanes != planes * block.expension:
        downsample = nn.Sequential(conv1x1(self.inplanes, planes*block.expension, stride),
                                  norm_layer(planes*block.expension))

      layers=[]
      layers.append(block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer))
      self.inplanes = planes * block.expension

      for i in range(1, blocks):
        layers.append(block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer))

      return nn.Sequential(*layers)

  def _forward_impl(self, x):
      x = self.conv1(x)
      x = self.bn1(x)
      x = self.relu(x)
      x = self.maxpool(x)

      x = self.layer1(x)
      x = self.layer2(x)
      x = self.layer3(x)
      x = self.layer4(x)

      x = self.avgpool(x)
      x = torch.flatten(x, 1)
      x = self.fc(x)
      return x

  def forward(self, x):
    return self._forward_impl(x)

class residualblock(nn.Module):
  expension = 1
  def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
    super(basicblock, self).__init__()
    if norm_layer is None:
      norm_layer = nn.BatchNorm2d
    if groups != 1 or base_width != 64:
      raise ValueError('BasicBlock only supports groups=1 and base_width=64')
    self.layer1 = conv3x3(inplanes, planes, stride)
    self.bn = norm_layer(planes)
    self.relu = nn.ReLU(inplace=True)
    self.layer2 = conv3x3(planes, planes)
    self.downsample = downsample
    self.stride = stride

  def forward(self, x):
    identity = x
    out = self.layer1(x)
    out = self.bn(out)
    out = self.relu(out)
    out = self.layer2(out)
    if self.downsample is not None:
      identity = self.downsample(x)
    out += identity
    out = self.relu(out)
    return out


class IdentityPadding(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(IdentityPadding, self).__init__()

        self.pooling = nn.MaxPool2d(1, stride=stride)
        self.add_channels = out_channels - in_channels

    def forward(self, x):
        out = F.pad(x, (0, 0, 0, 0, 0, self.add_channels))
        out = self.pooling(out)
        return out
    
def _resnet(arch, block, layers, pretrained, progress, **kwargs):
  model = ResNet(block, layers, **kwargs)
  if pretrained:
    state_dict = load_state_dict_from_url(model_urls[arch], progress=progress)
    model.load_state_dict(state_dict)
  return model

def resnet34(pretrained=False, progress=True, **kwargs):
  return _resnet('resnet34', basicblock, [3, 4, 6, 3], pretrained, progress, **kwargs)

def resnet50(pretrained=False, progress=True, **kwargs):
  return _resnet('resnet50', bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)

def resnet101(pretrained=False, progress=True, **kwargs):
  return _resnet('resnet101', bottleneck, [3, 4, 23, 3], pretrained, progress, **kwargs)

def resnet152(pretrained=False, progress=True, **kwargs):
  return _resnet('resnet152', bottleneck, [3, 8, 36, 3], pretrained, progress, **kwargs)

def wide_resnet50_2(pretrained=False, progress=True, **kwargs):
  kwargs['width_per_group'] = 64 * 2
  return _resnet('wide_resnet50_2', bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)

def resnext50_32X4d(pretrained=False, progress=True, **kwargs):
  kwargs['groups'] = 32
  kwargs['width_per_group'] = 4
  return _resnet('resnext50_32X4d', bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)

class ResNet_cifar10(nn.Module):
  def __init__(self, block, n, num_classes=10, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=None):
    super(ResNet_cifar10, self).__init__()
    if norm_layer is None:
      norm_layer = nn.BatchNorm2d
    self._norm_layer = norm_layer
    self.inplanes = 16
    self.dilation = 1
    if replace_stride_with_dilation is None:
      replace_stride_with_dilation = [False, False, False]
    if len(replace_stride_with_dilation) != 3:
      raise ValueError("replace_stride_with_dilation should be None"
                      f"or a 3-element tuple, got {replace_stride_with_dilation}")
    self.groups = groups
    self.base_width = width_per_group
    self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
    self.bn1 = norm_layer(self.inplanes)
    self.layer1 = self._make_layer(block, 16, n)
    self.layer2 = self._make_layer(block, 32, n, stride=2, dilate=replace_stride_with_dilation[0])
    self.layer3 = self._make_layer(block, 64, n, stride=2, dilate=replace_stride_with_dilation[1])
    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(64*block.expension, num_classes)

    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
      elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

    if zero_init_residual:
      for m in self.modules():
        if isinstance(m, bottleneck):
          nn.init.constant_(m.bn3.weight, 0)
        elif isinstance(m, basicblock):
          nn.init.constant_(m.bn2.weight, 0)

  def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
      norm_layer = self._norm_layer
      downsample = None
      previous_dilation = self.dilation
      if dilate:
        self.dilation *= stride
        stride = 1
      if stride != 1 or self.inplanes != planes * block.expension:
        downsample = IdentityPadding(self.inplanes, planes, stride)

      layers=[]
      layers.append(block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer))
      self.inplanes = planes * block.expension

      for i in range(1, blocks):
        layers.append(block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer))

      return nn.Sequential(*layers)

  def _forward_impl(self, x):
      x = self.conv1(x)
      x = self.bn1(x)

      x = self.layer1(x)
      x = self.layer2(x)
      x = self.layer3(x)

      x = self.avgpool(x)
      x = torch.flatten(x, 1)
      x = self.fc(x)
      return x

  def forward(self, x):
    return self._forward_impl(x)

def _resnetcifar(arch, block, layers, pretrained, progress, **kwargs):
  model = ResNet_cifar10(block, layers, **kwargs)
  if pretrained:
    state_dict = load_state_dict_from_url(model_urls[arch], progress=progress)
    model.load_state_dict(state_dict)
  return model

def resenet_cifar10(pretrained=False, progress=True, **kwargs):
  return _resnetcifar('resnet_cifar', basicblock, 9, pretrained, progress, **kwargs)

model = resenet_cifar10(pretrained=False)

torch.manual_seed(56)
np.random.seed(56)
random.seed(56)

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

transforms_train = transforms.Compose([
  transforms.RandomCrop(32, padding=4),
  transforms.RandomHorizontalFlip(),
  transforms.ToTensor(),
  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
transforms_test = transforms.Compose([
  transforms.ToTensor(),
  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

dataset_train = torchvision.datasets.CIFAR10(root='../dataset', train=True,
            download=True, transform=transforms_train)
dataset_test = torchvision.datasets.CIFAR10(root='../dataset', train=False,
             download=True, transform=transforms_test)

train_size = int(0.9 * len(dataset_train))
val_size = len(dataset_train) - train_size
dataset_train, dataset_val = random_split(dataset_train, [train_size, val_size])

train_loader = DataLoader(dataset_train, batch_size=128,
                        shuffle=True, num_workers=4)
val_loader = DataLoader(dataset_val, batch_size=128,
                       shuffle=False, num_workers=4)
test_loader = DataLoader(dataset_test, batch_size=128,
                       shuffle=False, num_workers=4)

optimizer = optim.SGD(model.parameters(), lr=0.1,
                    momentum=0.9, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
epochs = 164
decay_epoch = [120, 160]
scheduler = lr_scheduler.MultiStepLR(optimizer,
                 milestones=decay_epoch, gamma=0.1)


def train_model(model, train_dataloader, val_dataloader, criterion, scheduler, optimizer, num_epochs) :
    model.to(device)
    torch.backends.cudnn.benchmark = True
    
    train_accuracy_list = []
    val_accuracy_list = []
    train_loss_list = []
    val_loss_list = []

    for epoch in range(num_epochs) :
        print(f'Epoch {epoch + 1}/ {num_epochs}')
        print('*' * 30)

        # ====== 학습(Training) 단계 ======
        model.train() # 모델을 학습 모드로 설정
        
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in tqdm(train_dataloader, desc="Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels)

        epoch_train_loss = running_loss / len(train_dataloader.dataset)
        epoch_train_acc = running_corrects.double() / len(train_dataloader.dataset)
        
        scheduler.step()

        print(f'Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc.double():.4f}')
        
        # ====== 검증(Validation) 단계 ======
        model.eval() # 모델을 평가 모드로 설정
        
        best_val_acc = 0.0
        val_running_loss = 0.0
        val_running_corrects = 0
        
        with torch.no_grad(): # 검증 단계에서는 그라디언트 계산 비활성화
            for inputs, labels in tqdm(val_dataloader, desc="Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)

                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels)

        epoch_val_loss = val_running_loss / len(val_dataloader.dataset)
        epoch_val_acc = val_running_corrects.double() / len(val_dataloader.dataset)

        print(f'Validation Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc.double():.4f}')
        print('*' * 30)
        
        train_accuracy_list.append(epoch_train_acc.item())
        train_loss_list.append(epoch_train_loss)
        val_accuracy_list.append(epoch_val_acc.item())
        val_loss_list.append(epoch_val_loss)
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            print(f'New best model found at epoch {epoch + 1} with Validation Accuracy: {best_val_acc:.4f}. Saving checkpoint...')
            torch.save(model.state_dict(), 'best_model_checkpoint1.pth')

    return train_accuracy_list, val_accuracy_list, train_loss_list, val_loss_list

train_accuracy, val_accuracy, train_loss, val_loss = train_model(model, train_loader, val_loader, criterion, scheduler, optimizer, num_epochs=epochs)

# 학습과 검증 결과를 함께 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="w")

# 정확도(Accuracy) 그래프
ax1.plot(train_accuracy, label="Train Accuracy")
ax1.plot(val_accuracy, label="Validation Accuracy")
ax1.set_title("Accuracy over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True)

# 손실(Loss) 그래프
ax2.plot(train_loss, label="Train Loss")
ax2.plot(val_loss, label="Validation Loss")
ax2.set_title("Loss over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True)

plt.tight_layout()

plt.savefig('train_accuracy_plot1.png')
plt.show()

# ===== test_model 함수 호출 수정 =====
def test_model(model, dataloader) :
    model.to(device)
    model.eval()
    accuracy_list = []
    loss_list = []
    with torch.no_grad() :
        for inputs, labels in tqdm(dataloader) :
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            accuracy_list.append(torch.sum(preds == labels).item())
            loss_list.append(loss.item())
    return accuracy_list, loss_list

test_accuracy_list, test_loss_list = test_model(model, test_loader)

print(f'Test Accuracy : {np.sum(test_accuracy_list) / len(dataset_test):.4f}')