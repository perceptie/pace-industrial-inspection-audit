"""Pure torch inference-compatible ImageNet models (torchvision v0.21 layer definitions)."""
from pathlib import Path
import hashlib
import torch
from torch import nn

def conv(ci,co,k,stride=1,groups=1):
    return nn.Conv2d(ci,co,k,stride,k//2,groups=groups,bias=False)

class Residual(nn.Module):
    def __init__(self,ci,width,stride,bottle):
        super().__init__()
        co=width*(4 if bottle else 1)
        self.conv1=conv(ci,width,1 if bottle else 3,1 if bottle else stride)
        self.bn1=nn.BatchNorm2d(width)
        self.conv2=conv(width,width,3,stride if bottle else 1)
        self.bn2=nn.BatchNorm2d(width)
        if bottle:
            self.conv3=conv(width,co,1)
            self.bn3=nn.BatchNorm2d(co)
        self.relu=nn.ReLU(inplace=True)
        self.downsample=nn.Sequential(conv(ci,co,1,stride),nn.BatchNorm2d(co)) if ci!=co or stride!=1 else nn.Identity()
    def forward(self,x):
        y=self.relu(self.bn1(self.conv1(x)))
        y=self.bn2(self.conv2(y))
        if hasattr(self,'conv3'):
            y=self.bn3(self.conv3(self.relu(y)))
        return self.relu(y+self.downsample(x))

class ResNet(nn.Module):
    def __init__(self,depth):
        super().__init__()
        self.conv1=conv(3,64,7,2)
        self.bn1=nn.BatchNorm2d(64)
        self.relu=nn.ReLU(inplace=True)
        self.maxpool=nn.MaxPool2d(3,2,1)
        ci=64
        for i,(width,count) in enumerate(zip([64,128,256,512],[2,2,2,2] if depth==18 else [3,4,6,3])):
            layers=[]
            for j in range(count):
                layers.append(Residual(ci,width,2 if i and j==0 else 1,depth==50))
                ci=width*(4 if depth==50 else 1)
            setattr(self,'layer'+str(i+1),nn.Sequential(*layers))
        self.fc=nn.Linear(ci,1000)
    def embed(self,x,multi=False):
        x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x=self.layer1(x)
        p=self.layer2(x);q=self.layer3(p);r=self.layer4(q)
        return torch.cat([a.mean((2,3)) for a in (p,q,r)],1) if multi else r.mean((2,3))
    def forward(self,x):
        return self.fc(self.embed(x))
def mbconv(ci,co,k=1,stride=1,groups=1,act=None):
    layers=[conv(ci,co,k,stride,groups),nn.BatchNorm2d(co,eps=.001,momentum=.01)]
    if act:layers.append(act(inplace=True))
    return nn.Sequential(*layers)
class Squeeze(nn.Module):
    def __init__(self,c):
        super().__init__()
        v=c//4;d=max(8,int(v+4)//8*8)
        if d<.9*v:d+=8
        self.fc1=nn.Conv2d(c,d,1)
        self.fc2=nn.Conv2d(d,c,1)
    def forward(self,x):
        scale=self.fc2(torch.relu(self.fc1(x.mean((2,3),keepdim=True))))
        return x*nn.functional.hardsigmoid(scale)
class MobileBlock(nn.Module):
    def __init__(self,ci,k,ce,co,se,hs,stride):
        super().__init__()
        act=nn.Hardswish if hs else nn.ReLU
        seq=[mbconv(ci,ce,act=act)] if ci!=ce else []
        seq.append(mbconv(ce,ce,k,stride,ce,act))
        if se:seq.append(Squeeze(ce))
        seq.append(mbconv(ce,co))
        self.block=nn.Sequential(*seq)
        self.skip=ci==co and stride==1
    def forward(self,x):
        y=self.block(x)
        return x+y if self.skip else y
class MobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        config=[(3,16,16,0,0,1),(3,64,24,0,0,2),(3,72,24,0,0,1),
                (5,72,40,1,0,2),(5,120,40,1,0,1),(5,120,40,1,0,1),
                (3,240,80,0,1,2),(3,200,80,0,1,1),(3,184,80,0,1,1),
                (3,184,80,0,1,1),(3,480,112,1,1,1),(3,672,112,1,1,1),
                (5,672,160,1,1,2),(5,960,160,1,1,1),(5,960,160,1,1,1)]
        ci=16;seq=[mbconv(3,ci,3,2,act=nn.Hardswish)]
        for k,ce,co,se,hs,stride in config:
            seq.append(MobileBlock(ci,k,ce,co,se,hs,stride));ci=co
        self.features=nn.Sequential(*seq,mbconv(ci,960,act=nn.Hardswish))
        self.classifier=nn.Sequential(nn.Linear(960,1280),nn.Hardswish(),nn.Dropout(.2),nn.Linear(1280,1000))
    def forward(self,x):
        return self.classifier(self.features(x).mean((2,3)))
FILES={'r18':'resnet18-f37072fd','r34':'resnet34-b627a593','r50':'resnet50-11ad3fa6','mobile':'mobilenet_v3_large-5c1a4163'}
def backbone(arch):
    model=MobileNet() if arch=='mobile' else ResNet(int(arch[1:]))
    filename=FILES[arch]+'.pth'
    path=Path(__file__).resolve().parents[1]/'weights'/filename
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model
def binary_model(arch):
    model=backbone(arch)
    if arch=='mobile':model.classifier[-1]=nn.Linear(1280,1)
    else:model.fc=nn.Linear(model.fc.in_features,1)
    return model

