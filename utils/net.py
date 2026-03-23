import torch
from  torch import nn
import numpy as np
import torch.nn.functional as F


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega_0=2):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                            1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(5 / self.in_features) / self.omega_0,
                                            np.sqrt(5 / self.in_features) / self.omega_0)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class CBR(nn.Module):
    def __init__(self, r_1 ,r_2 ,r_3,mid_channel):
        super(CBR, self).__init__()

        self.U_net = nn.Sequential(SineLayer(1, mid_channel, is_first=True),
                                   SineLayer(mid_channel, mid_channel, is_first=True),
                                   nn.Linear(mid_channel, r_1))

        self.V_net = nn.Sequential(SineLayer(1, mid_channel, is_first=True),
                                   SineLayer(mid_channel, mid_channel, is_first=True),
                                   nn.Linear(mid_channel, r_2))

        self.W_net = nn.Sequential(SineLayer(1, mid_channel, is_first=True),
                                   SineLayer(mid_channel, mid_channel, is_first=True),
                                   nn.Linear(mid_channel, r_3))
    def forward(self, centre, U_input, V_input, W_input):
        U = self.U_net(U_input)
        V = self.V_net(V_input)
        W = self.W_net(W_input)

        centre = centre.permute(1 ,2 ,0)
        centre = centre @ U.t()
        centre = centre.permute(2 ,1 ,0)
        centre = centre @ V.t()
        centre = centre.permute(0 ,2 ,1)
        centre = centre @ W.t()
        return centre


class DAR(nn.Module):
    def __init__(self, n1, n2, n3, hidden_dim=16):
        super(DAR, self).__init__()
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3

        # 定义全连接层
        self.fc1 = SineLayer(n1 + n2 + n3, hidden_dim)
        self.fc2 = SineLayer(hidden_dim, hidden_dim)
        self.fc4 = SineLayer(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, n1 * n2 * n3)

    def forward(self, x):
        # 通过全连接层
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        x = x.view( self.n1, self.n2, self.n3)
        return x

