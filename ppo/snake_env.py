"""10x10 貪吃蛇環境。一次同時跑很多盤，全部用 numpy 陣列計算。

grid 記錄每一格「還要幾步才會空出來」：0 = 空格，1 = 尾巴，數字最大的是蛇頭。
這樣蛇往前走一步，只要把整個 grid 減 1，再把新的蛇頭填上去就好。
"""
import numpy as np

SIZE = 10
CELLS = SIZE * SIZE
INITIAL_LENGTH = 4
MAX_SCORE = CELLS - INITIAL_LENGTH
MAX_STEPS_WITHOUT_FOOD = 2 * CELLS

# 上、右、下、左 (列的變化, 欄的變化)。第 i 個方向的反方向是 (i + 2) % 4
MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

REWARD_FOOD = 1.0
REWARD_DEATH = -1.0  # 撞死，或太久沒吃到食物


class SnakeEnv:
    def __init__(self, count, seed=None):
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.index = np.arange(count)
        self.grid = np.zeros((count, SIZE, SIZE), dtype=np.int16)
        self.head = np.zeros((count, 2), dtype=np.int64)
        self.food = np.zeros((count, 2), dtype=np.int64)
        self.direction = np.zeros(count, dtype=np.int64)
        self.length = np.zeros(count, dtype=np.int64)
        self.hunger = np.zeros(count, dtype=np.int64)  # 距離上次吃到食物幾步
        self.reset(self.index)

    def reset(self, which):
        """重新開始指定的幾盤：從中間出發，身體在左邊，面向右。"""
        if len(which) == 0:
            return
        middle = SIZE // 2
        self.grid[which] = 0
        for i in range(INITIAL_LENGTH):
            self.grid[which, middle, middle - i] = INITIAL_LENGTH - i
        self.head[which] = middle
        self.direction[which] = 1
        self.length[which] = INITIAL_LENGTH
        self.hunger[which] = 0
        self._place_food(which)

    def _place_food(self, which):
        """在空格中隨機挑一格放食物。"""
        if len(which) == 0:
            return
        noise = self.rng.random((len(which), CELLS))
        noise[self.grid[which].reshape(len(which), CELLS) > 0] = -1
        cell = noise.argmax(axis=1)
        self.food[which, 0], self.food[which, 1] = cell // SIZE, cell % SIZE

    def legal_actions(self):
        """不能直接回頭，其他方向都可以選，包含會撞死的方向。"""
        legal = np.ones((self.count, 4), dtype=bool)
        legal[self.index, (self.direction + 2) % 4] = False
        return legal

    def observe(self):
        """整張地圖，共四層：蛇頭、身體、食物、棋盤範圍。"""
        planes = np.zeros((self.count, 4, SIZE, SIZE), dtype=np.float32)
        planes[self.index, 0, self.head[:, 0], self.head[:, 1]] = 1
        planes[:, 1] = self.grid / CELLS  # 數值越小，越快空出來
        planes[self.index, 2, self.food[:, 0], self.food[:, 1]] = 1
        planes[:, 3] = 1  # 卷積會在棋盤外補 0，所以網路分得出牆壁在哪
        return planes

    def step(self, actions):
        """每一盤各走一步。結束的盤會自動重新開始。

        回傳 (獎勵, 是否結束, 結束資訊)，結束資訊是 [(第幾盤, 得分, 原因), ...]
        """
        self.direction = np.array(actions)  # 一定要複製，不然重新開始時會改到訓練紀錄
        target = self.head + MOVES[self.direction]
        hit_wall = ((target < 0) | (target >= SIZE)).any(axis=1)
        safe = np.where(hit_wall[:, None], self.head, target)  # 避免超出陣列範圍

        ate = ~hit_wall & (target == self.food).all(axis=1)
        # 沒吃到食物時尾巴會往前移，所以全部減 1
        self.grid -= ((self.grid > 0) & ~ate[:, None, None]).astype(np.int16)
        hit_body = ~hit_wall & (self.grid[self.index, safe[:, 0], safe[:, 1]] > 0)

        self.length += ate
        self.hunger = np.where(ate, 0, self.hunger + 1)
        alive = ~(hit_wall | hit_body)
        self.head = np.where(alive[:, None], target, self.head)
        moved = np.flatnonzero(alive)
        self.grid[moved, self.head[moved, 0], self.head[moved, 1]] = self.length[moved]

        won = self.length == CELLS
        starved = alive & (self.hunger >= MAX_STEPS_WITHOUT_FOOD)
        done = ~alive | won | starved
        reward = np.where(ate, REWARD_FOOD, 0.0) + np.where(~alive | starved, REWARD_DEATH, 0.0)

        info = []
        for i in np.flatnonzero(done):
            reason = "win" if won[i] else "wall" if hit_wall[i] else "body" if hit_body[i] else "starved"
            info.append((int(i), int(self.length[i] - INITIAL_LENGTH), reason))
        self._place_food(np.flatnonzero(ate & ~done))
        self.reset(np.flatnonzero(done))
        return reward.astype(np.float32), done, info
