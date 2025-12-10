import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial

import pywt
import pywt.data
import torch
import torch.nn.functional as F
import torchvision.ops


class DeformableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DeformableConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride if type(stride) == tuple else (stride, stride)
        self.padding = padding
        # init weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        # offset conv
        self.conv_offset_mask = nn.Conv2d(in_channels, 3 * kernel_size * kernel_size, kernel_size=kernel_size,
                                          stride=stride, padding=self.padding, bias=True)
        # init
        self.reset_parameters()
        self._init_weight()

    def reset_parameters(self):
        n = self.in_channels * (self.kernel_size**2)
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.zero_()

    def _init_weight(self):
        # init offset_mask conv
        nn.init.constant_(self.conv_offset_mask.weight, 0.01)
        nn.init.constant_(self.conv_offset_mask.bias, 0.0)

    def forward(self, x):
        out = self.conv_offset_mask(x)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)

        x = torchvision.ops.deform_conv2d(input=x, offset=offset,  weight=self.weight, bias=self.bias,
                                          padding=self.padding, mask=mask, stride=self.stride)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.GELU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(max_out) * x
class HF(nn.Module):
    def __init__(self,in_channels):
        super(HF, self).__init__()
        self.in_channels = in_channels
        self.channel = ChannelAttention(self.in_channels)
        self.out_channels = in_channels
        self.deformableconv2d = nn.Sequential(
            DeformableConv2d(self.in_channels,self.out_channels),
            nn.GELU()
        )
        self.conv = nn.Conv2d(self.in_channels,self.out_channels,kernel_size=1)
    def forward(self, x):
        x1 = self.channel(x)
        x2 = self.deformableconv2d(x1)
        return x2

class LF(nn.Module):
    def __init__(self, in_channels, ratio=2):
        super(LF, self).__init__()
        self.in_channels = in_channels
        self.mid_channels = in_channels*ratio
        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channels, self.mid_channels, 3, padding=1, bias=False),
            nn.GELU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels, 3, padding=1, bias=False),
            nn.GELU()
        )
        self.sigmoid = nn.Sigmoid()
        self.conv4 = nn.Conv2d(3*self.in_channels, self.in_channels, 1,bias=False)
    def forward(self, x):
        x1 = self.conv1(x)
        x2,x3 = x1.chunk(2, dim=1)
        x3 = self.conv2(x3)
        out = torch.cat((x,x2,x3),dim=1)
        out = self.conv4(out)
        return out

def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c // 4, padding=pad)
    return x


class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, bias=True, wt_levels=3, wt_type='db1'):
        super(WTConv2d, self).__init__()

        assert in_channels == out_channels

        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.wt_function = partial(wavelet_transform, filters=self.wt_filter)
        self.iwt_function = partial(inverse_wavelet_transform, filters=self.iwt_filter)

        self.base_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', stride=1, dilation=1,
                      groups=in_channels, bias=bias),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size, padding='same', stride=1, dilation=1,
                       groups=in_channels * 4, bias=False) for _ in range(self.wt_levels)]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride,
                                                   groups=in_channels)
        else:
            self.do_stride = None
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 5, stride=1, dilation=2, padding=4),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0),
            nn.GELU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 3, stride=1, dilation=2, padding=2),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0),
            nn.GELU()
        )
        self.block_HF = nn.Sequential(
            nn.Conv2d(3 * in_channels, in_channels, kernel_size=3, padding=1),
            nn.GELU(),
            HF(in_channels),
            nn.Conv2d(in_channels, 3 * in_channels, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.block_LF = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.GELU(),
            LF(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=True, groups=2),
            nn.ReLU(),
        )

    def forward(self, x):

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []
        curr_l_levels = []

        y = x
        y0 = self.conv1(y)
        y1 = self.conv2(y0)
        curr_x_ll = y

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = self.wt_function(curr_x_ll)
            curr_x_ll = curr_x[:, :, 0, :, :]

            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])

        next_x_ll = 0

        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()
            curr_x_ll = curr_x_ll + next_x_ll
            curr_1, curr_2, curr_3 = curr_x_h[:, :, 0, :, :], curr_x_h[:, :, 1, :, :], curr_x_h[:, :, 2, :, :]
            curr_h = torch.cat([curr_1, curr_2, curr_3], dim=1)
            curr_h = self.block_HF(curr_h)
            curr_l = self.block_LF(curr_x_ll)
            curr_x = torch.cat([curr_l, curr_h], dim=1)
            next_x_ll = self.iwt_function(curr_x)
            if i == 0:
                next_x_ll = self.conv3(torch.cat([next_x_ll, y], dim=1))
            elif i == 1:
                next_x_ll = self.conv4(torch.cat([next_x_ll, y0], dim=1))
            else:
                next_x_ll = self.conv5(torch.cat([next_x_ll, y1], dim=1))
            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0

        x = self.base_scale(self.base_conv(y))
        x = x + x_tag

        if self.do_stride is not None:
            x = self.do_stride(x)

        return x


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x):
        return torch.mul(self.weight, x)


if __name__ == '__main__':
    x = torch.randn(16, 32, 96, 96)
    model = WTConv2d(in_channels=32, out_channels=32)
    y = model(x)
    print(y.shape)