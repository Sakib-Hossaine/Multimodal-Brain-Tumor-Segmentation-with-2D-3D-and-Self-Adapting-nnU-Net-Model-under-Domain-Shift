from torch import nn
class Conv2(nn.Module):
 def __init__(self,a,b,norm='group'):
  super().__init__(); G=nn.GroupNorm(min(8,b),b) if norm=='group' else nn.BatchNorm2d(b); self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),G,nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1,bias=False),G,nn.ReLU(inplace=True))
 def forward(self,x):return self.net(x)
class UNet2D(nn.Module):
 def __init__(self,in_channels=3,out_channels=1,base_channels=32,norm='group'):
  super().__init__(); c=base_channels; self.enc1=Conv2(in_channels,c,norm);self.enc2=Conv2(c,2*c,norm);self.enc3=Conv2(2*c,4*c,norm);self.enc4=Conv2(4*c,8*c,norm);self.pool=nn.MaxPool2d(2);self.mid=Conv2(8*c,16*c,norm);self.up=nn.ModuleList([nn.ConvTranspose2d(16*c,8*c,2,2),nn.ConvTranspose2d(8*c,4*c,2,2),nn.ConvTranspose2d(4*c,2*c,2,2),nn.ConvTranspose2d(2*c,c,2,2)]);self.dec=nn.ModuleList([Conv2(16*c,8*c,norm),Conv2(8*c,4*c,norm),Conv2(4*c,2*c,norm),Conv2(2*c,c,norm)]);self.out=nn.Conv2d(c,out_channels,1)
 def forward(self,x):
  s=[]
  for e in [self.enc1,self.enc2,self.enc3,self.enc4]: x=e(x);s.append(x);x=self.pool(x)
  x=self.mid(x)
  for up,dec,skip in zip(self.up,self.dec,reversed(s)):x=dec(__import__('torch').cat([up(x),skip],1))
  return self.out(x)
