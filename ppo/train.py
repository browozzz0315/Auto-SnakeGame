"""用 PPO 訓練 10x10 貪吃蛇。

    python train.py --minutes 10            從頭訓練
    python train.py --minutes 10 --resume   從上次的進度接著練
    加上 --final-lr 5e-5 可以讓學習率慢慢降低，後期進步比較穩定
"""
import argparse
import csv
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import SnakeNet, choose_best
from snake_env import SnakeEnv

# 可以用環境變數換資料夾，同時跑不同的實驗
FOLDER = Path(os.environ.get("SNAKE_CHECKPOINTS", Path(__file__).parent / "checkpoints"))
INDEX = FOLDER / "index.csv"
LATEST = FOLDER / "latest.pt"
BEST = FOLDER / "best.pt"

ENVS = 256           # 同時玩幾盤
STEPS = 64           # 每盤走幾步後更新一次
EPOCHS = 3           # 同一批經驗重複學幾次
BATCH = 2048
LEARNING_RATE = 5e-4
GAMMA = 0.99         # 越接近 1，越重視未來的食物
LAMBDA = 0.95        # 評估每一步好壞時，要往後看多遠
CLIP = 0.2           # PPO 的核心：每次更新，選擇的機率最多只能改變約 20%
ENTROPY = 0.01       # 鼓勵多嘗試不同方向
# 練到這些步數時存檔，之後可以回放比較
SNAPSHOTS = [0, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000]


CHECK_EVERY = 2_000_000  # 每練這麼多步就評分一次，保留成績最好的版本


def evaluate(net, games=200, seed=12345):
    """用固定的一組食物玩 200 場，只算每盤的第一場，避免短命的場次被重複計算。"""
    env = SnakeEnv(games, seed)
    scores, reasons = {}, Counter()
    while len(scores) < games:
        _, _, info = env.step(choose_best(net, env))
        for i, score, reason in info:
            if i not in scores:
                scores[i] = score
                reasons[reason] += 1
    values = np.array(list(scores.values()))
    return values.mean(), values.max(), dict(reasons)


def collect(net, env, gamma=GAMMA):
    """讓目前的網路去玩，把每一步的局面、選擇和獎勵記錄下來。"""
    data = {name: [] for name in ("planes", "legal", "action", "logp", "value", "reward", "done")}
    scores = []
    with torch.no_grad():
        for _ in range(STEPS):
            planes, legal = torch.from_numpy(env.observe()), torch.from_numpy(env.legal_actions())
            logits, value = net(planes, legal)
            choice = torch.distributions.Categorical(logits=logits)
            action = choice.sample()
            reward, done, info = env.step(action.numpy())
            scores += [score for _, score, _ in info]
            for name, item in (("planes", planes), ("legal", legal), ("action", action),
                               ("logp", choice.log_prob(action)), ("value", value),
                               ("reward", torch.from_numpy(reward)), ("done", torch.from_numpy(done))):
                data[name].append(item)
        _, last_value = net(torch.from_numpy(env.observe()), torch.from_numpy(env.legal_actions()))
    data = {name: torch.stack(items) for name, items in data.items()}

    # 從後往前算每一步「比預期好多少」(advantage)
    advantage = torch.zeros_like(data["reward"])
    running = torch.zeros(ENVS)
    for t in reversed(range(STEPS)):
        alive = (~data["done"][t]).float()
        next_value = last_value if t == STEPS - 1 else data["value"][t + 1]
        surprise = data["reward"][t] + gamma * next_value * alive - data["value"][t]
        running = surprise + gamma * LAMBDA * alive * running
        advantage[t] = running
    data["advantage"] = advantage
    data["target"] = advantage + data["value"]
    return {name: item.flatten(0, 1) for name, item in data.items()}, scores


def update(net, optimizer, data):
    """比預期好的選擇增加機率，比預期差的減少，但每次不能改太多。"""
    total = ENVS * STEPS
    for _ in range(EPOCHS):
        for rows in torch.randperm(total).split(BATCH):
            logits, value = net(data["planes"][rows], data["legal"][rows])
            choice = torch.distributions.Categorical(logits=logits)
            ratio = (choice.log_prob(data["action"][rows]) - data["logp"][rows]).exp()
            advantage = data["advantage"][rows]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

            policy_loss = -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
            value_loss = 0.5 * (value - data["target"][rows]).pow(2).mean()
            loss = policy_loss + 0.5 * value_loss - ENTROPY * choice.entropy().mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()


def save_latest(net, optimizer, step):
    """先寫到暫存檔再換過去，中途斷電也不會弄壞原本的進度。"""
    temporary = LATEST.with_suffix(".tmp")
    torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, temporary)
    os.replace(temporary, LATEST)


def recorded_steps():
    if not INDEX.exists():
        return set()
    with INDEX.open(encoding="utf-8") as file:
        return {int(row["step"]) for row in csv.DictReader(file)}


def keep_best(net, step):
    """訓練時成績會上下晃動，所以另外保留評分最高的版本。"""
    mean, _, reasons = evaluate(net)
    best = torch.load(BEST)["mean"] if BEST.exists() else -1
    if mean > best:
        torch.save({"net": net.state_dict(), "step": step, "mean": float(mean)}, BEST)
    print(f"[評分] {step:,} 步：平均 {mean:.1f} 顆，結束原因 {reasons}{'，目前最佳' if mean > best else ''}", flush=True)


def save_snapshot(net, step):
    if step in recorded_steps():
        return
    mean, best, reasons = evaluate(net)
    torch.save(net.state_dict(), FOLDER / f"step_{step}.pt")
    is_new = not INDEX.exists()
    with INDEX.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["step", "average_score", "best_score"])
        writer.writerow([step, f"{mean:.1f}", best])
    print(f"[存檔] {step:,} 步：平均 {mean:.1f} 顆，最高 {best}，結束原因 {reasons}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--final-lr", type=float, help="訓練結束時的學習率，預設維持不變")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="越接近 1，越重視未來")
    args = parser.parse_args()

    FOLDER.mkdir(exist_ok=True)
    net = SnakeNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    step = 0
    if args.resume:
        saved = torch.load(LATEST)
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
    elif INDEX.exists():
        raise SystemExit(f"{FOLDER} 裡已經有訓練紀錄。要接著練請加 --resume，要重來請先把資料夾改名。")
    else:
        save_snapshot(net, 0)

    env = SnakeEnv(ENVS)
    started = last_report = time.time()
    first_step = step
    recent = []
    final_lr = args.lr if args.final_lr is None else args.final_lr
    while (progress := (time.time() - started) / (args.minutes * 60)) < 1:
        # 每次都重新設定，因為接續訓練時會載入舊的學習率
        for group in optimizer.param_groups:
            group["lr"] = args.lr + (final_lr - args.lr) * progress
        data, scores = collect(net, env, args.gamma)
        update(net, optimizer, data)
        recent = (recent + scores)[-1000:]
        previous, step = step, step + ENVS * STEPS

        if any(previous < mark <= step for mark in SNAPSHOTS):
            save_snapshot(net, step)
            save_latest(net, optimizer, step)
        if previous // CHECK_EVERY != step // CHECK_EVERY:
            keep_best(net, step)
        if time.time() - last_report > 20:
            last_report = time.time()
            speed = (step - first_step) / (last_report - started)
            average = np.mean(recent) if recent else 0
            print(f"{step:,} 步，最近 {len(recent)} 場平均 {average:.1f} 顆，每秒 {speed:,.0f} 步", flush=True)
            save_latest(net, optimizer, step)

    save_latest(net, optimizer, step)
    save_snapshot(net, step)


if __name__ == "__main__":
    main()
