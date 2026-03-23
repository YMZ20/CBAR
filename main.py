import time, random
import torch
from torch import optim
import numpy as np
import scipy.io
import math
from utils.net import CBR
from utils.tool import normalize
from utils.tool import group_sparse, hsi_show
from sklearn.metrics import roc_auc_score
from utils.net import DAR
import matplotlib.pyplot as plt

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(316)
dtype = torch.cuda.FloatTensor
###################
# Here are the hyperparameters.
max_iter =  1301
gamma_1 = 4 * 10e-5
gamma_2 = 1 * 10e-3
down = 10
k_1, k_2 = 4, 4
k_3, k_4 = 1, 1
###################
t1 = time.time()
dataset = 'data/abu-airport-4.mat'
mat = scipy.io.loadmat(dataset)
X_np = mat["data"]
map = mat['map']
X_np = X_np.astype(np.float64)
X_np = normalize(X_np)
X = torch.from_numpy(X_np).type(dtype).cuda()
[n_1, n_2, n_3] = X.shape
mid_channel = n_2
r_1 = int(n_1 / down)
r_2 = int(n_2 / down)
r_3 = int(n_3 / down)

gt_np = X_np
gt = torch.from_numpy(gt_np).type(dtype).cuda()

centre = torch.Tensor(r_1, r_2, r_3).type(dtype)
stdv = 1 / math.sqrt(centre.size(0))
centre.data.uniform_(-stdv, stdv)
U_input = torch.from_numpy(np.array(range(1, n_1 + 1))).reshape(n_1, 1).type(dtype)
V_input = torch.from_numpy(np.array(range(1, n_2 + 1))).reshape(n_2, 1).type(dtype)
W_input = torch.from_numpy(np.array(range(1, n_3 + 1))).reshape(n_3, 1).type(dtype)

z = torch.cat((torch.arange(1, n_1 + 1),torch.arange(1, n_2 + 1),torch.arange(1, n_3 + 1),), dim=0).type(dtype)

background_net = CBR(r_1, r_2, r_3, mid_channel).type(dtype)
params = list(background_net.parameters())
centre.requires_grad = True
params += [centre]
b_optimizier = optim.Adam(params, lr = 0.0002, weight_decay = 0.1)

###############################
anomaly_net = DAR(n_1, n_2, n_3).type(dtype)
params = list(anomaly_net.parameters())
a_optimizier = optim.Adam(params, lr = 0.0002, weight_decay = 0.1)
###############################
best_auc = 0
r = 0.0
X_old = torch.ones_like(X)
S = 0
print(dataset)

for iter in range(max_iter):
    X_Out = background_net(centre, U_input, V_input, W_input)
    r_hat = torch.norm(X_Out.clone().detach() - X_old, 2) / torch.norm(X_old, 2)
    loss = torch.norm((X - S).detach() - X_Out, 2)
    loss = loss + gamma_1 * group_sparse(X_Out[1:, :, :] - X_Out[:-1, :, :], k=k_1, dim=1)
    loss = loss + gamma_1 * group_sparse(X_Out[:, 1:, :] - X_Out[:, :-1, :], k=k_2, dim=2)
    b_optimizier.zero_grad()
    loss.backward(retain_graph=True)
    b_optimizier.step()
    ########################################
    S = anomaly_net(z)
    loss1 = 10 * torch.norm((X - X_Out).detach() - S, 2)
    loss1 = loss1 + 0.5 * gamma_2 * group_sparse(S, k=k_3, dim=1)
    loss1 = loss1 + 0.5 * gamma_2 * group_sparse(S, k=k_4, dim=2)
    a_optimizier.zero_grad()
    loss1.backward(retain_graph=True)
    a_optimizier.step()

S1 = np.sqrt(np.sum(np.power(S.cpu().detach().numpy(), 2), 2))
S1 = (S1 - np.min(S1)) / (np.max(S1) - np.min(S1))
d1 = S1.reshape(-1, 1)
d2 = map.reshape(-1, 1)
auc_v = roc_auc_score(d2, d1)
best_map = S1
t2 = time.time()

w = f" CBAR--- auc: {auc_v:.4f}, time: {t2 - t1:.2f} "
print(w)

show = [30, 10, 20]
plt.figure(figsize=(45, 20))
plt.subplot(141)
hsi_show(X, show, 'original')
plt.subplot(142)
hsi_show(X_Out, show, 'background')
plt.subplot(143)
plt.imshow(map)
plt.title('GT')
plt.axis('off')
plt.subplot(144)
plt.imshow(S1)
plt.axis('off')
plt.title(f'CBAR \n auc:{auc_v:.4f}')
plt.axis('off')
plt.savefig(f'detection_map.pdf', dpi=300, bbox_inches='tight')
plt.show()



