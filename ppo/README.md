# 10x10 PPO 貪吃蛇

只給神經網路看整張地圖，讓它自己學會不撞牆、找食物、避開身體。需要 Python、PyTorch 和 NumPy。

```powershell
python train.py --minutes 10            # 從頭訓練
python train.py --minutes 10 --resume   # 從上次的進度接著練
python train.py --minutes 70 --resume --gamma 0.997 --lr 2e-4 --final-lr 2e-5   # 練到後期用的設定
python replay.py                        # 觀看不同訓練階段的蛇
python test_env.py                      # 核對遊戲規則
```

* `snake_env.py`：遊戲規則，一次同時跑很多盤。
* `model.py`：看整張地圖的神經網路。
* `train.py`：PPO 訓練。各階段的模型存在 `checkpoints`，不會提交到 git。
* `replay.py`：回放視窗，會顯示想往各方向走的機率，以及對局面的評估。

吃到食物 +1，撞死或連續 200 步沒吃到食物 -1，沒有其他提示。

## 目前成績

| 版本 | 平均 | 填滿整個畫面 |
|---|---|---|
| 基因演算法 (同樣 10x10，輸入是算好的 11 個提示) | 65.3 | 1% |
| PPO，3,601 萬步 | 82.3 | 63% |
| PPO，6,001 萬步 | 90.7 | 89% |

各玩 1000 場，滿分 96 顆。過程記錄在 `NIGHT_LOG.md`。
