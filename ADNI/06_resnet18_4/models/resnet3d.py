import math
import torch
import torch.nn as nn


class AgeEncoding(nn.Module):
    """Same age encoding logic as the original project."""
    def __init__(self, d_model, dropout, out_dim, max_len=240):
        super(AgeEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).float()
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

        self.fc6 = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.LayerNorm(512),
            nn.Linear(512, out_dim),
        )

    def forward(self, x, age_id):
        y = torch.autograd.Variable(self.pe[age_id, :], requires_grad=False)
        y = self.fc6(y)
        x = x + y
        return self.dropout(x)


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_layer=None):
        super(BasicBlock3D, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm3d

        self.conv1 = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = norm_layer(planes)

        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv3d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNet3D18(nn.Module):
    """
    3D ResNet-18 feature extractor compatible with the existing project.

    expansion=1 -> standard ResNet-18 widths: 64, 128, 256, 512
    expansion>1 -> wider ResNet-18: 64*expansion, 128*expansion, ...
    """

    def __init__(self, in_channel=1, feat_dim=1024, expansion=1, type_name='conv3x3x3', norm_type='Instance'):
        super(ResNet3D18, self).__init__()
        del type_name  # kept only for config compatibility

        if norm_type == 'Instance':
            norm_layer = nn.InstanceNorm3d
        else:
            norm_layer = nn.BatchNorm3d
        self._norm_layer = norm_layer

        base = 64 * expansion
        self.inplanes = base

        self.stem = nn.Sequential(
            nn.Conv3d(in_channel, base, kernel_size=7, stride=2, padding=3, bias=False),
            norm_layer(base),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(base, blocks=2, stride=1)
        self.layer2 = self._make_layer(base * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(base * 4, blocks=2, stride=2)
        self.layer4 = self._make_layer(base * 8, blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc6 = nn.Sequential(
            nn.Linear(base * 8 * BasicBlock3D.expansion, feat_dim)
        )
        self.age_encoder = AgeEncoding(512, 0.1, feat_dim)

        self._initialize_weights()

    def _make_layer(self, planes, blocks, stride):
        layers = [BasicBlock3D(self.inplanes, planes, stride=stride, norm_layer=self._norm_layer)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(self.inplanes, planes, stride=1, norm_layer=self._norm_layer))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm3d, nn.InstanceNorm3d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.1)

    def load(self, checkpoint):
        model_dict = self.state_dict()
        pretrained_dict = torch.load(checkpoint, map_location='cpu')['state_dict']
        pretrained_dict = {
            k[6:]: v for k, v in list(pretrained_dict.items())
            if k[6:] in model_dict and 'fc6' not in k and 'classifier' not in k
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)
        print([k for k, _ in list(pretrained_dict.items())])
        return pretrained_dict.keys()

    def freeze(self, pretrained_dict_keys):
        for name, param in self.named_parameters():
            if name in pretrained_dict_keys:
                param.requires_grad = False

    def save(self, checkpoint):
        torch.save(self.state_dict(), checkpoint)

    def forward(self, x, age_id=None):
        z = self.stem(x)
        z = self.layer1(z)
        z = self.layer2(z)
        z = self.layer3(z)
        z = self.layer4(z)
        z = self.avgpool(z)
        z = torch.flatten(z, 1)
        z = self.fc6(z)
        if age_id is not None:
            z = self.age_encoder(z, age_id)
        return z
