import torch
from torch import nn
class Block(nn.Module):
 def __init__(self,a,b,k):
  super().__init__(); pad=tuple(x//2 for x in k); self.net=nn.Sequential(nn.Conv3d(a,b,k,padding=pad,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.01,inplace=True),nn.Conv3d(b,b,k,padding=pad,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.01,inplace=True))
 def forward(self,x):return self.net(x)
class UNet3D(nn.Module):
 def __init__(self,in_channels=3,out_channels=1,base_channels=16):
  super().__init__(); c=base_channels; k=(1,3,3); self.enc1=Block(in_channels,c,k);self.enc2=Block(c,2*c,k);self.enc3=Block(2*c,4*c,k);self.enc4=Block(4*c,8*c,(3,3,3));self.pools=nn.ModuleList([nn.MaxPool3d((1,2,2)),nn.MaxPool3d((1,2,2)),nn.MaxPool3d((1,2,2)),nn.MaxPool3d((2,2,2))]);self.mid=Block(8*c,16*c,(3,3,3));self.up=nn.ModuleList([nn.ConvTranspose3d(16*c,8*c,2,2),nn.ConvTranspose3d(8*c,4*c,(1,2,2),(1,2,2)),nn.ConvTranspose3d(4*c,2*c,(1,2,2),(1,2,2)),nn.ConvTranspose3d(2*c,c,(1,2,2),(1,2,2))]);self.dec=nn.ModuleList([Block(16*c,8*c,(3,3,3)),Block(8*c,4*c,k),Block(4*c,2*c,k),Block(2*c,c,k)]);self.out=nn.Conv3d(c,out_channels,1)
 def forward(self,x):
  s=[]
  for i,e in enumerate([self.enc1,self.enc2,self.enc3,self.enc4]):x=e(x);s.append(x);x=self.pools[i](x)
  x=self.mid(x)
  for up,dec,skip in zip(self.up,self.dec,reversed(s)):
   x=up(x)
   if x.shape[2:]!=skip.shape[2:]:x=torch.nn.functional.interpolate(x,size=skip.shape[2:],mode='trilinear',align_corners=False)
   x=dec(torch.cat([x,skip],1))
  return self.out(x)
