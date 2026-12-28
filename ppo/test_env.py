"""用一份寫法完全不同、一次只玩一盤的簡單版本，核對 SnakeEnv 的規則。"""
import numpy as np

from snake_env import CELLS, INITIAL_LENGTH, MAX_STEPS_WITHOUT_FOOD, MOVES, SIZE, SnakeEnv


def start_body():
    return [(SIZE // 2, SIZE // 2 - i) for i in range(INITIAL_LENGTH)]


def full_loop():
    """一條經過每一格的迴圈：第 0 欄往上走，其餘每列來回走。照著走一定能填滿畫面。"""
    path = [(r, c) for r in range(SIZE) for c in (range(1, SIZE) if r % 2 == 0 else range(SIZE - 1, 0, -1))]
    path += [(r, 0) for r in range(SIZE - 1, -1, -1)]
    return {cell: path[(i + 1) % CELLS] for i, cell in enumerate(path)}


def direction_to(cell, target):
    return [tuple(move) for move in MOVES].index((target[0] - cell[0], target[1] - cell[1]))


def test_matches_simple_version(count=48, steps=6000):
    env = SnakeEnv(count, seed=1)
    rng = np.random.default_rng(2)
    bodies = [start_body() for _ in range(count)]
    hunger = [0] * count
    seen = {}
    loop = full_loop()
    for _ in range(steps):
        foods = [tuple(food) for food in env.food]
        actions = []
        for i in range(count):
            if i < 4:  # 照固定迴圈走，測試填滿畫面
                action = direction_to(bodies[i][0], loop[bodies[i][0]])
                if action == (env.direction[i] + 2) % 4:
                    action = (action + 1) % 4
                actions.append(action)
                continue
            if i < 8:  # 一直右轉繞圈，測試太久沒吃到食物
                actions.append((env.direction[i] + 1) % 4)
                continue
            legal = np.flatnonzero(env.legal_actions()[i]) if rng.random() < 0.02 else None
            if legal is None:  # 多半選安全又靠近食物的方向，才會測到長蛇
                options = []
                for a in range(4):
                    if a == (env.direction[i] + 2) % 4:
                        continue
                    cell = (bodies[i][0][0] + MOVES[a][0], bodies[i][0][1] + MOVES[a][1])
                    inside = 0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE
                    danger = not inside or cell in bodies[i][:-1]
                    distance = abs(cell[0] - foods[i][0]) + abs(cell[1] - foods[i][1])
                    options.append((danger, distance, a))
                actions.append(min(options)[2])
            else:
                actions.append(rng.choice(legal))
        reward, done, info = env.step(np.array(actions))
        reasons = {i: (score, reason) for i, score, reason in info}

        for i in range(count):
            body = bodies[i]
            cell = (body[0][0] + MOVES[actions[i]][0], body[0][1] + MOVES[actions[i]][1])
            ate = cell == foods[i]
            rest = body if ate else body[:-1]
            wall = not (0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE)
            dead = wall or cell in rest
            body = [cell] + rest
            hunger[i] = 0 if ate else hunger[i] + 1
            reason = ("wall" if wall else "body" if dead else "win" if len(body) == CELLS
                      else "starved" if hunger[i] >= MAX_STEPS_WITHOUT_FOOD else None)
            assert done[i] == (reason is not None)
            assert reward[i] == (1 if ate else 0) - (1 if reason in ("wall", "body", "starved") else 0)
            if reason:
                score = (len(bodies[i]) if dead else len(body)) - INITIAL_LENGTH  # 撞死那一步不會變長
                assert reasons[i] == (score, reason)
                seen[reason] = seen.get(reason, 0) + 1
                body, hunger[i] = start_body(), 0
            bodies[i] = body
            # grid 的數字要能還原出整條蛇，食物不能在蛇身上
            order = sorted(((env.grid[i, r, c], (r, c)) for r, c in zip(*np.nonzero(env.grid[i]))), reverse=True)
            assert [cell for _, cell in order] == body
            assert tuple(env.food[i]) not in body
    assert set(seen) == {"wall", "body", "win", "starved"}
    print("規則一致，測到的結束原因：", seen)


def test_step_keeps_actions_unchanged():
    """訓練會保留傳進來的選擇當紀錄，環境不能改到它。"""
    env = SnakeEnv(8, seed=1)
    for _ in range(20):  # 一直往上走，一定會有蛇撞牆重來
        actions = np.zeros(8, dtype=np.int64)
        env.step(actions)
        assert (actions == 0).all(), "環境改到了傳進來的選擇"
        env.direction[:] = 0
    print("選擇紀錄沒有被改動")


if __name__ == "__main__":
    test_step_keeps_actions_unchanged()
    test_matches_simple_version()
