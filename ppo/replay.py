"""回放：觀看 PPO 在不同訓練階段的蛇。先執行 train.py 產生紀錄。

← → 切換階段、↑ ↓ 調整速度、空白鍵 暫停、R 換一組食物、ESC 離開
"""
import csv
import random
import tkinter as tk

import numpy as np
import torch

from model import SnakeNet
from snake_env import INITIAL_LENGTH, SIZE, SnakeEnv
from train import FOLDER, INDEX

CELL = 56
SPEEDS = [4, 10, 30, 120]  # 每秒走幾步
ARROWS = "↑→↓←"
REASONS = {"win": "填滿整個畫面！", "wall": "撞牆", "body": "撞到自己", "starved": "太久沒吃到食物"}


class Replay:
    def __init__(self, window, entries):
        self.window, self.entries = window, entries
        self.selected, self.speed, self.paused = len(entries) - 1, 1, False
        self.seed = random.randrange(2**32)
        self.title = tk.Label(window, font=("Microsoft JhengHei", 14, "bold"))
        self.title.pack(pady=(8, 0))
        self.status = tk.Label(window, font=("Microsoft JhengHei", 11))
        self.status.pack()
        self.canvas = tk.Canvas(window, width=SIZE * CELL, height=SIZE * CELL, bg="white", highlightthickness=0)
        self.canvas.pack(padx=12, pady=8)
        tk.Label(window, text="← → 切換階段　↑ ↓ 速度　空白鍵 暫停　R 換食物　ESC 離開", fg="gray",
                 font=("Microsoft JhengHei", 10)).pack(pady=(0, 8))
        window.bind("<Key>", self.on_key)
        self.timer = None
        self.load()

    def load(self):
        self.step_count, self.average = self.entries[self.selected]
        self.net = SnakeNet()
        self.net.load_state_dict(torch.load(FOLDER / f"step_{self.step_count}.pt"))
        self.restart()

    def restart(self):
        """種子相同時，每個階段的第一顆食物位置都一樣。"""
        self.env = SnakeEnv(1, self.seed)
        self.ending = None
        self.think()
        self.draw()
        self.schedule(0)

    def think(self):
        with torch.no_grad():
            logits, value = self.net(torch.from_numpy(self.env.observe()), torch.from_numpy(self.env.legal_actions()))
        self.chances = logits.softmax(dim=1)[0].numpy()
        self.value = value.item()

    def schedule(self, delay):
        if self.timer:
            self.window.after_cancel(self.timer)
        self.timer = self.window.after(delay or 1000 // SPEEDS[self.speed], self.tick)

    def tick(self):
        self.timer = None
        if self.ending:
            self.restart()
            return
        if not self.paused:
            before = (self.env.grid.copy(), self.env.food.copy(), self.env.head.copy(), self.env.length.copy())
            _, _, info = self.env.step(np.array([self.chances.argmax()]))
            if info:
                # 環境會自動重新開始，所以畫面停在結束前的最後一刻
                self.env.grid, self.env.food, self.env.head, self.env.length = before
                self.ending = (info[0][1], REASONS[info[0][2]])
            else:
                self.think()
            self.draw()
        self.schedule(2000 if self.ending else 0)

    def on_key(self, event):
        if event.keysym in ("Left", "Right"):
            self.selected = (self.selected + (1 if event.keysym == "Right" else -1)) % len(self.entries)
            self.load()
        elif event.keysym == "Up":
            self.speed = min(len(SPEEDS) - 1, self.speed + 1)
        elif event.keysym == "Down":
            self.speed = max(0, self.speed - 1)
        elif event.keysym == "space":
            self.paused = not self.paused
        elif event.keysym.lower() == "r":
            self.seed = random.randrange(2**32)
            self.restart()
        elif event.keysym == "Escape":
            self.window.destroy()
            return
        self.draw()

    def draw(self):
        score = self.ending[0] if self.ending else self.env.length[0] - INITIAL_LENGTH
        self.title["text"] = f"訓練 {self.step_count:,} 步（{self.selected + 1}/{len(self.entries)}）　平均 {self.average} 顆"
        chances = "　".join(f"{arrow} {chance:.0%}" for arrow, chance in zip(ARROWS, self.chances))
        self.status["text"] = (f"這場 {score} 顆　　想走的方向：{chances}　　局面評估 {self.value:.1f}"
                               + ("　　暫停中" if self.paused else ""))

        canvas = self.canvas
        canvas.delete("all")
        for i in range(SIZE + 1):
            canvas.create_line(i * CELL, 0, i * CELL, SIZE * CELL, fill="#e4e4e4")
            canvas.create_line(0, i * CELL, SIZE * CELL, i * CELL, fill="#e4e4e4")
        grid = self.env.grid[0]
        # 數字從大到小，就是從蛇頭到尾巴的順序
        cells = sorted(zip(*np.nonzero(grid)), key=lambda cell: -grid[cell])
        points = [(c * CELL + CELL / 2, r * CELL + CELL / 2) for r, c in cells]
        canvas.create_line(*[xy for point in points for xy in point], fill="#2db400", width=CELL * 0.7,
                           capstyle="round", joinstyle="round")
        self.dot(points[0], CELL * 0.35, "#005f1e")
        row, column = self.env.food[0]
        self.dot((column * CELL + CELL / 2, row * CELL + CELL / 2), CELL * 0.3, "red")
        if self.ending:
            middle = SIZE * CELL / 2
            canvas.create_rectangle(middle - 170, middle - 34, middle + 170, middle + 34, fill="#222", outline="")
            canvas.create_text(middle, middle, text=self.ending[1], fill="white", font=("Microsoft JhengHei", 20, "bold"))

    def dot(self, center, radius, color):
        x, y = center
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline="")


def main():
    if not INDEX.exists():
        raise SystemExit("找不到訓練紀錄，請先執行 python train.py")
    with INDEX.open(encoding="utf-8") as file:
        entries = [(int(row["step"]), row["average_score"]) for row in csv.DictReader(file)]
    window = tk.Tk()
    window.title("PPO 各階段回放")
    window.resizable(False, False)
    Replay(window, entries)
    window.mainloop()


if __name__ == "__main__":
    main()
