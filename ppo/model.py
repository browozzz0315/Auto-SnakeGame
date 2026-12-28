"""看整張地圖的神經網路：同時輸出「該往哪走」和「目前局面有多好」。"""
import torch
from torch import nn

from snake_env import SIZE


class SnakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * SIZE * SIZE, 128), nn.ReLU(),
        )
        self.policy = nn.Linear(128, 4)  # 上、右、下、左各有多想走
        self.value = nn.Linear(128, 1)   # 預估接下來能拿到多少分
        # 一開始讓四個方向的機率差不多，才會多方嘗試
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)
        self.to(memory_format=torch.channels_last)

    def forward(self, planes, legal):
        # channels_last 只是換個記憶體排列方式，在 CPU 上算比較快
        features = self.body(planes.contiguous(memory_format=torch.channels_last))
        logits = self.policy(features).masked_fill(~legal, -1e9)
        return logits, self.value(features).squeeze(-1)


@torch.no_grad()
def choose_best(net, env):
    """每一盤都選網路最想走的方向 (評分與回放時使用)。"""
    logits, _ = net(torch.from_numpy(env.observe()), torch.from_numpy(env.legal_actions()))
    return logits.argmax(dim=1).numpy()
