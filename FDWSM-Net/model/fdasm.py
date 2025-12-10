import torch
from torch import nn
import torch.nn.functional as F
#import pytorch_wavelets as wavelets
from model.fdaws import WTConv2d

class wtlayer(nn.Module):
    def __init__(self, inchannel, outchannel):
        super(wtlayer, self).__init__()
        self.wtconv = WTConv2d(inchannel,outchannel)
        self.downconv = nn.Conv2d(inchannel,inchannel,kernel_size=3,padding=1,stride=2)

    def forward(self, x):
        out = self.wtconv(x)
        out = self.downconv(out)
        return out

class FDASM(nn.Module):
    def __init__(self, sensing_rate):
        super(FDASM, self).__init__()
        self.sensing_rate = sensing_rate
        self.base = 32
        self.blocksize = 32
        n_feats_dmcs = 64

        if sensing_rate == 0.5:
            # 0.5000
            self.fdwt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 2
            self.m2 = 2
            self.amplify = 0

        elif sensing_rate == 0.25:
            # 0.2500
            self.fdwt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 4, kernel_size=1, padding=0, stride=1, bias=False)
            )
            self.m1 = 4
            self.m2 = 4
            self.amplify = 4

        elif sensing_rate == 0.125:
            # 0.1250
            self.fdwt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False)
            )
            self.m1 = 2
            self.m2 = 4
            self.amplify = 4

        elif sensing_rate == 0.0625:
            # 0.0625
            self.fdwt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 4, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 4
            self.m2 = 8
            self.amplify = 8

        elif sensing_rate == 0.03125:
            # 0.03125

            self.fdwt = nn.Sequential(
                nn.Conv2d(1, n_feats_dmcs, kernel_size=3, padding=1, stride=1, bias=False),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                wtlayer(n_feats_dmcs, n_feats_dmcs),
                nn.Conv2d(n_feats_dmcs, 2, kernel_size=1, padding=0, stride=1, bias=False),
            )
            self.m1 = 2
            self.m2 = 8
            self.amplify = 8
        self.initial = nn.Sequential(
            nn.Conv2d(self.m1, self.m2 ** 2, kernel_size=1, padding=0, stride=1, bias=False),
        )
        self.base = int(self.base + self.amplify)

        self.conv1 = nn.Conv2d(1, self.base, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv3 = nn.Conv2d(1, self.base, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv2 = nn.Conv2d(self.base, 1, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv4 = nn.Conv2d(2*self.base,self.base,kernel_size=1)
        self.num_layers = 8

        modules_tmp = [
            SMRM(dim=self.base, m1=self.m1, m2=self.m2, fdwt=self.fdwt, init=self.initial, layers=_) for _ in
            range(self.num_layers)
        ]

        self.SMRM = nn.ModuleList(modules_tmp)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.fdwt(x)
        x = self.initial(y)
        initial = nn.PixelShuffle(self.m2)(x)
        out = self.relu(self.conv1(initial))

        for i in range(self.num_layers):
            out = self.SMRM[i](out ,y)

        out = self.conv2(out)
        return out + initial, initial


class CAB(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(CAB, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out) * x


class DBHAB(nn.Module):
    def __init__(self, dim):
        super(DBHAB, self).__init__()
        self.dim = dim
        self.conv_qkv = nn.Sequential(
            nn.Conv2d(dim, 3*dim, kernel_size=1),
            nn.Conv2d(3*dim,3*dim,kernel_size=3, padding=1, stride=1, groups=dim)
        )

        self.norm1 = nn.BatchNorm2d(dim)
        self.scale = dim ** -0.5
        self.softmax = nn.Softmax(dim=1)
        self.dwconv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3,padding=1,groups=dim),
            nn.Conv2d(dim, dim, kernel_size=1)
        )
        self.cab = CAB(dim, 8)
    def forward(self, x):
        b, c, h, w = x.size()
        x = self.norm1(x)
        ca = self.cab(x)
        qkv = self.conv_qkv(x)
        q,k,v = qkv.chunk(3, dim=1)
        q = q.view(b, c,-1)
        k = k.view(b, c, -1)
        v = v.view(b, c, -1)
        att =torch.matmul(q, k.transpose(1, 2))
        att = self.softmax(att * self.scale)
        out = torch.matmul(att,v).view(b, c, h, w)
        out = out + ca
        out = self.dwconv(out)
        return out


class ResBlock(nn.Module):
    def __init__(self, dim):
        super(ResBlock, self).__init__()

        self.res = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )

    def forward(self, x):
        return x + self.res(x)
class LDE(nn.Module):
    def __init__(self, dim, growth_rate=2.0, bias=True):
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(dim,hidden_dim, 3, 1, 1, groups=dim, bias=bias),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1, 0, bias=bias)
        )
        self.act =nn.GELU()
        self.sigmoid = nn.Sigmoid()
        self.conv_1 = nn.Conv2d(hidden_dim, dim, 3, 1, 1, bias=bias)

    def forward(self, x):
        x_0 = x
        x = self.conv_0(x)
        x = self.act(x)
        x = self.conv_1(x)
        x = self.sigmoid(x)
        x = x_0*x
        return x

class SMFAM(nn.Module):
    def __init__(self, dim=36, bias=True):
        super(SMFAM, self).__init__()
        self.linear_0 = nn.Conv2d(dim, dim*2, 1, 1, 0, bias=bias)
        self.linear_1 = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
        self.linear_2 = nn.Conv2d(2*dim, 1, 1, 1, 0, bias=bias)

        self.lde = LDE(dim, 2, bias)

        self.dw_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)

        self.gelu = nn.GELU()
        self.down_scale = 2

    def forward(self, f):
        _,_,h,w = f.shape
        y, x = self.linear_0(f).chunk(2, dim=1)
        x_s = self.dw_conv(F.adaptive_max_pool2d(x, (h // self.down_scale, w // self.down_scale)))
        x_v = torch.var(x, dim=(-2,-1), keepdim=True)
        x_l = x * F.interpolate(self.gelu(self.linear_1(x_s +  x_v  )), size=(h,w), mode='nearest') # F.interpolate 上采样
        y_d = self.lde(y)
        out = torch.cat([x_l ,y_d],dim=1)
        out = self.linear_2(out)
        return out



class SMRM(nn.Module):
    def __init__(self, dim=32, m1=2, m2=2, fdwt=None, init=None, layers=None):
        super(SMRM, self).__init__()
        self.fdwt = fdwt
        self.init = init
        self.dim = dim
        self.m1 = m1
        self.m2 = m2
        self.x_conv1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=2, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )
        self.x_conv2 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=2, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )
        self.x_conv3 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, padding=0, stride=2, bias=True),
            nn.ReLU(),
        )

        self.mix0 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=1, bias=True),
            nn.ReLU(),
        )
        self.mix1 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/2
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=2, bias=True),
            nn.ReLU(),
        )

        self.mix2 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/4大小
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=4, bias=True),
            nn.ReLU(),
        )
        self.mix3 = nn.Sequential(
            nn.Conv2d(m1, (m2 ** 2), kernel_size=1, padding=0, stride=1, bias=True),
            nn.ReLU(),
            nn.PixelShuffle(m2),
            # 1/8大小
            nn.Conv2d(1, dim, kernel_size=3, padding=1, stride=8, bias=True),
            nn.ReLU(),
        )
        self.mix4 = nn.Conv2d(in_channels=2 * dim, out_channels=dim, kernel_size=1, bias=True)
        self.mix5 = nn.Conv2d(in_channels=2 * dim, out_channels=dim, kernel_size=1, bias=True)
        self.mix6 = nn.Conv2d(in_channels=2 * dim, out_channels=dim, kernel_size=1, bias=True)

        self.conv3 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.conv6 = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.conv8 = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=3, padding=1, bias=True, groups=4),
            nn.ReLU(),
            nn.PixelShuffle(2)
        )
        self.conv9 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.conv10 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU()
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(2, dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(dim, 1, kernel_size=3, padding=1, bias=True),
            nn.ReLU()
        )

        self.conv1 = nn.Conv2d(1, self.dim, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv2 = nn.Conv2d(self.dim, 1, kernel_size=3, padding=1, stride=1, bias=True)

        self.o11 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o21 = nn.Parameter(torch.tensor(0.7), requires_grad=True)
        self.o12 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o22 = nn.Parameter(torch.tensor(0.7), requires_grad=True)
        self.o13 = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.o23 = nn.Parameter(torch.tensor(0.7), requires_grad=True)

        self.res = ResBlock(dim)
        self.att = DBHAB(dim) if (layers + 1) % 4 == 0 else None
        self.base = SMFAM(self.dim)

    def forward(self, x, y=None):
        y0 = self.mix0(y)
        y1 = self.mix1(y)  # 1/2
        y2 = self.mix2(y)  # 1/4
        y3 = self.mix3(y)  # 1/8
        f1 = self.x_conv1(x)
        f1 = torch.cat((f1, y1), dim=1)
        f1 = self.mix4(f1)
        f2 = self.x_conv2(f1)
        f2 = torch.cat((f2, y2), dim=1)
        f2 = self.mix5(f2)
        f3 = self.x_conv3(f2)
        f3 = torch.cat((f3, y3), dim=1)
        f3 = self.mix6(f3)
        f4 = self.conv4(f3)  # 1/4
        f4 = self.conv5(torch.cat([f4, f2], dim=1))
        f5 = self.conv6(f4)  # 1/4
        f5 = self.conv7(torch.cat([f5, f1], dim=1))
        f6 = self.conv6(f5)

        tmp12 = self.base(f6)

        delta = self.fdwt(tmp12) - y
        init_delta = self.conv1(nn.PixelShuffle(self.m2)(self.init(delta)))
        f6 = f6 + self.res(init_delta)

        f6 = f6 + self.att(f6) if self.att is not None else f6
        f7 = self.conv9(torch.cat([f6, y0], dim=1))  # 1/1
        f8 = self.conv10(torch.cat([f7, x], dim=1))  # 1/1

        return f8

if __name__ == '__main__':
    x = torch.randn(16,1,96,96)
    model = FDASM(0.25)
    y,_ = model(x)
    print(y.shape)