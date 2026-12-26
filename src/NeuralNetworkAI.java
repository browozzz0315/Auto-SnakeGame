import java.awt.Point;
import java.awt.Dimension;
import java.util.List;

public class NeuralNetworkAI implements AI_Decision_Maker {
    private final NeuralNetwork neuralNetwork;

    public NeuralNetworkAI(double[] genes) {
        this.neuralNetwork = new NeuralNetwork(GameSettings.NUM_INPUTS, GameSettings.NUM_HIDDEN, GameSettings.NUM_OUTPUTS);
        this.neuralNetwork.setGenome(genes);
    }

    public NeuralNetworkAI(String filePath) {
        this.neuralNetwork = NeuralNetwork.loadFromFile(filePath, GameSettings.NUM_INPUTS, GameSettings.NUM_HIDDEN, GameSettings.NUM_OUTPUTS);
        if (this.neuralNetwork == null) {
            System.err.println("Failed to load neural network from file: " + filePath);
        }
    }

    // 模型是否成功載入 (檔案不存在或基因長度不符時為 false)
    public boolean isLoaded() {
        return neuralNetwork != null;
    }

    /**
     * 這是一個簡單的範例，實際中你需要根據你的基因設計來寫決策邏輯
     * 統一訓練和實際遊戲的邏輯
     * 根據訓練好的基因決定下一步移動方向
     * 1. 初始蛇和食物位置
     * 2. 根據基因來決定移動方向的邏輯
     * 3. 移動、檢查碰撞、吃食物的邏輯
     * 4. 記錄得分和步數
     */
    @Override
    public char decideDirection(List<Point> snakeBody, Point food, Dimension boardSize) {
        if (neuralNetwork == null) {
            return 'R'; // fallback to a default direction
        }
        char currentDirection = getCurrentDirection(snakeBody);

        // 添加安全檢查 - 避免立即撞死
        char[] possibleMoves = new char[3];
        possibleMoves[0] = currentDirection;           // Forward
        possibleMoves[1] = turnLeft(currentDirection);  // Left
        possibleMoves[2] = turnRight(currentDirection); // Right

        // 檢查每個方向的安全性
        boolean[] isSafe = new boolean[3];
        Point head = snakeBody.get(0);

        for (int i = 0; i < 3; i++) {
            Point nextPos = getNextPosition(head, possibleMoves[i]);
            isSafe[i] = isPositionSafe(nextPos, snakeBody, boardSize);
        }
        double[] outputs = neuralNetwork.predict(createInputVector(
                head, food, currentDirection, isSafe, lookAhead(snakeBody, possibleMoves, isSafe, boardSize)));

        // 找出最高分且安全的移動
        double maxSafeOutput = Double.NEGATIVE_INFINITY;
        int bestSafeIndex = -1;

        for (int i = 0; i < 3; i++) {
            if (isSafe[i] && outputs[i] > maxSafeOutput) {
                maxSafeOutput = outputs[i];
                bestSafeIndex = i;
            }
        }

        // 如果有安全的移動，選擇最佳的
        if (bestSafeIndex != -1) {
            return possibleMoves[bestSafeIndex];
        }

        double maxOutput = outputs[0];
        int bestOutputIndex = 0;
        for (int i = 1; i < 3; i++) {
            if (outputs[i] > maxOutput) {
                maxOutput = outputs[i];
                bestOutputIndex = i;
            }
        }
        return possibleMoves[bestOutputIndex];
    }

    /**
     * 所有輸入都以蛇頭目前的方向為準，與輸出 (直走、左轉、右轉) 一致，
     * 這樣同一個策略不必針對上下左右各學一次。
     * [0..2] 前、左、右是否危險 (1 = 危險)
     * [3]    食物在右邊 (1)、左邊 (-1) 或同一直線 (0)
     * [4]    食物在前方 (1)、後方 (-1) 或同一橫線 (0)
     * [5..7] 往前、左、右走之後還剩多少活動空間 (0 ~ 1)
     * [8..10] 往前、左、右走之後是否還追得到自己的尾巴 (1 = 追得到)
     */
    private double[] createInputVector(Point head, Point food, char direction, boolean[] isSafe, double[] ahead) {
        Point forward = getNextPosition(new Point(0, 0), direction);
        Point right = getNextPosition(new Point(0, 0), turnRight(direction));
        int dx = food.x - head.x;
        int dy = food.y - head.y;

        return new double[]{
                isSafe[0] ? 0 : 1,
                isSafe[1] ? 0 : 1,
                isSafe[2] ? 0 : 1,
                Integer.signum(dx * right.x + dy * right.y),
                Integer.signum(dx * forward.x + dy * forward.y),
                ahead[0],
                ahead[1],
                ahead[2],
                ahead[3],
                ahead[4],
                ahead[5]
        };
    }

    /**
     * 用 flood fill 找出往每個方向走之後能到達的區域。危險的方向都是 0。
     * [0..2] 能到達的格子數，除以全部的空格數
     * [3..5] 區域是否碰得到尾巴。尾巴會一直往前移，碰得到通常就代表有路可以離開
     */
    private double[] lookAhead(List<Point> snakeBody, char[] moves, boolean[] isSafe, Dimension boardSize) {
        int unit = GameSettings.UNIT_SIZE;
        // 無條件進位，與 isPositionSafe 的邊界判斷一致
        int cols = (boardSize.width + unit - 1) / unit;
        int rows = (boardSize.height + unit - 1) / unit;

        // 0 = 空格，-1 = 身體，1 以上 = 屬於第幾塊區域。尾巴下一步會移開，視為空格
        int[] region = new int[cols * rows];
        int free = cols * rows;
        for (int i = 0; i < snakeBody.size() - 1; i++) {
            Point p = snakeBody.get(i);
            int cell = p.y / unit * cols + p.x / unit;
            if (region[cell] == 0) free--;
            region[cell] = -1;
        }

        // 走一步之後的尾巴位置
        Point tail = snakeBody.get(snakeBody.size() - 2);
        int tailCell = tail.y / unit * cols + tail.x / unit;

        double[] ahead = new double[6];
        int[] regionSize = new int[4];
        int[] queue = new int[free];
        for (int i = 0; i < 3; i++) {
            if (!isSafe[i]) continue;
            Point start = getNextPosition(snakeBody.get(0), moves[i]);
            int startCell = start.y / unit * cols + start.x / unit;

            // 同一塊區域只需要計算一次
            if (region[startCell] == 0) {
                int newId = i + 1;
                int count = 0;
                queue[count++] = startCell;
                region[startCell] = newId;
                for (int q = 0; q < count; q++) {
                    int cell = queue[q];
                    int x = cell % cols;
                    if (x > 0 && region[cell - 1] == 0) { region[cell - 1] = newId; queue[count++] = cell - 1; }
                    if (x < cols - 1 && region[cell + 1] == 0) { region[cell + 1] = newId; queue[count++] = cell + 1; }
                    if (cell >= cols && region[cell - cols] == 0) { region[cell - cols] = newId; queue[count++] = cell - cols; }
                    if (cell < region.length - cols && region[cell + cols] == 0) { region[cell + cols] = newId; queue[count++] = cell + cols; }
                }
                regionSize[newId] = count;
            }
            int id = region[startCell];
            ahead[i] = (double) regionSize[id] / free;
            ahead[i + 3] = touches(region, tailCell, id, cols) ? 1 : 0;
        }
        return ahead;
    }

    // 指定格子的上下左右是否有屬於該區域的格子
    private boolean touches(int[] region, int cell, int id, int cols) {
        int x = cell % cols;
        return (x > 0 && region[cell - 1] == id)
                || (x < cols - 1 && region[cell + 1] == id)
                || (cell >= cols && region[cell - cols] == id)
                || (cell < region.length - cols && region[cell + cols] == id);
    }

    private char getCurrentDirection(List<Point> snakeBody) {
        if (snakeBody.size() < 2) return 'R';
        Point head = snakeBody.get(0);
        Point neck = snakeBody.get(1);
        if (head.x > neck.x) return 'R';
        if (head.x < neck.x) return 'L';
        if (head.y > neck.y) return 'D';
        if (head.y < neck.y) return 'U';
        return 'R';
    }

    private char turnLeft(char direction) {
        switch (direction) {
            case 'U': return 'L';
            case 'L': return 'D';
            case 'D': return 'R';
            case 'R': return 'U';
        }
        return direction;
    }

    private char turnRight(char direction) {
        switch (direction) {
            case 'U': return 'R';
            case 'R': return 'D';
            case 'D': return 'L';
            case 'L': return 'U';
        }
        return direction;
    }

    // ============== 輔助方法 ==============
    private Point getNextPosition(Point current, char direction) {
        Point next = new Point(current);
        switch (direction) {
            case 'U': next.y -= GameSettings.UNIT_SIZE; break;
            case 'D': next.y += GameSettings.UNIT_SIZE; break;
            case 'L': next.x -= GameSettings.UNIT_SIZE; break;
            case 'R': next.x += GameSettings.UNIT_SIZE; break;
        }
        return next;
    }

    private boolean isPositionSafe(Point pos, List<Point> snakeBody, Dimension boardSize) {
        // 檢查邊界
        if (pos.x < 0 || pos.x >= boardSize.width || pos.y < 0 || pos.y >= boardSize.height) {
            return false;
        }

        // 檢查身體碰撞（排除尾巴，因為下一步尾巴會移動）
        for (int i = 0; i < snakeBody.size() - 1; i++) {
            if (snakeBody.get(i).equals(pos)) {
                return false;
            }
        }

        return true;
    }
}