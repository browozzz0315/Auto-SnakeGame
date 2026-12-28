import java.awt.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class SnakeSimulator {

    // 遊戲常數，與 GamePanel 保持一致
    private final int UNIT_SIZE = 25;
    private static final int INITIAL_LENGTH = 4;
    private final int SCREEN_WIDTH;
    private final int SCREEN_HEIGHT;
    private final int GAME_UNITS;

    // 蛇的身體座標
    private List<Point> snakeBody;
    // 食物的座標
    private Point food;
    // 隨機數生成器
    private Random random;
    // 遊戲狀態
    private boolean running;
    // 蛇的移動方向
    private char direction;
    // 遊戲步數
    private int steps;
    private int TOTAL_STEPS;

    public SnakeSimulator(int width, int height) {
        this(width, height, new Random());
    }

    // 傳入固定種子的 Random 可以重現同一組食物
    public SnakeSimulator(int width, int height, Random random) {
        this.SCREEN_WIDTH = width;
        this.SCREEN_HEIGHT = height;
        this.GAME_UNITS = (SCREEN_WIDTH * SCREEN_HEIGHT) / (UNIT_SIZE * UNIT_SIZE);
        this.random = random;
    }

    // 執行一場完整的遊戲，並回傳得分與步數
    // maxStepsWithoutFood：連續這麼多步沒吃到食物就結束，避免無限繞圈
    public SimulationResult run(AI_Decision_Maker ai, int maxStepsWithoutFood) {
        reset();

        while (running && steps < maxStepsWithoutFood) {
            step(ai);
        }

        return new SimulationResult(getScore(), TOTAL_STEPS);
    }

    // 走一步
    public void step(AI_Decision_Maker ai) {
        direction = ai.decideDirection(snakeBody, food, new Dimension(SCREEN_WIDTH, SCREEN_HEIGHT));
        move();
        checkFood();
        checkCollisions();
    }

    // 初始化遊戲
    public void reset() {
        snakeBody = new ArrayList<>();
        // 與 GamePanel 相同：從畫面中心開始，長度為 4
        int startX = (SCREEN_WIDTH / (2 * UNIT_SIZE)) * UNIT_SIZE;
        int startY = (SCREEN_HEIGHT / (2 * UNIT_SIZE)) * UNIT_SIZE;
        for (int i = 0; i < INITIAL_LENGTH; i++) {
            snakeBody.add(new Point(startX - i * UNIT_SIZE, startY));
        }

        direction = 'R'; // 預設向右
        running = true;
        steps = 0;
        TOTAL_STEPS = 0;

        // 放置初始食物
        placeFood();
    }

    // 移動邏輯
    private void move() {
        Point head = new Point(snakeBody.get(0));

        switch (direction) {
            case 'U':
                head.y -= UNIT_SIZE;
                break;
            case 'D':
                head.y += UNIT_SIZE;
                break;
            case 'L':
                head.x -= UNIT_SIZE;
                break;
            case 'R':
                head.x += UNIT_SIZE;
                break;
        }

        snakeBody.add(0, head);
        // 如果沒有吃到食物，移除尾巴
        if (!head.equals(food)) {
            snakeBody.remove(snakeBody.size() - 1);
        }
        TOTAL_STEPS++;
        steps++;
    }

    // 檢查是否吃到食物
    private void checkFood() {
        if (snakeBody.get(0).equals(food)) {
            steps = 0;
            if (isBoardFull()) {
                running = false; // 畫面已填滿，沒有地方可以放食物
                return;
            }
            placeFood();
        }
    }

    // 檢查碰撞
    private void checkCollisions() {
        Point head = snakeBody.get(0);

        // 檢查是否撞牆
        if (head.x < 0 || head.x >= SCREEN_WIDTH || head.y < 0 || head.y >= SCREEN_HEIGHT) {
            running = false;
        }

        // 檢查是否撞到自己
        for (int i = 1; i < snakeBody.size(); i++) {
            if (head.equals(snakeBody.get(i))) {
                running = false;
            }
        }
    }

    // 放置食物 (不能生成在蛇身上)
    private void placeFood() {
        do {
            int x = random.nextInt(SCREEN_WIDTH / UNIT_SIZE) * UNIT_SIZE;
            int y = random.nextInt(SCREEN_HEIGHT / UNIT_SIZE) * UNIT_SIZE;
            food = new Point(x, y);
        } while (snakeBody.contains(food));
    }

    // 獲取得分
    public int getScore() {
        return snakeBody.size() - INITIAL_LENGTH;
    }

    public List<Point> getSnakeBody() {
        return snakeBody;
    }

    public Point getFood() {
        return food;
    }

    public boolean isRunning() {
        return running;
    }

    public boolean isBoardFull() {
        return snakeBody.size() >= GAME_UNITS;
    }

    // 距離上次吃到食物走了幾步
    public int getStepsSinceFood() {
        return steps;
    }

    // 模擬結果類別
    public static class SimulationResult {
        public int score;
        public int steps;

        public SimulationResult(int score, int steps) {
            this.score = score;
            this.steps = steps;
        }
    }
}