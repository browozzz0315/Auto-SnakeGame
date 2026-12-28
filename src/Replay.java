import javax.swing.*;
import java.awt.*;
import java.awt.event.KeyAdapter;
import java.awt.event.KeyEvent;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

// 各代回放：觀看訓練過程中不同世代最強的蛇。先執行 Train --history 產生紀錄
public class Replay extends JPanel {

    private static final int TICK_MS = 16;
    private static final int RESTART_DELAY_MS = 2000;
    private static final int[] SPEEDS = {15, 60, 240, 1000}; // 每秒走幾步
    private static final int HEADER_HEIGHT = 84;

    // 一個世代的紀錄
    private static class Entry {
        final int generation;
        final double averageScore;
        final AI_Decision_Maker ai;

        Entry(int generation, double averageScore, AI_Decision_Maker ai) {
            this.generation = generation;
            this.averageScore = averageScore;
            this.ai = ai;
        }
    }

    private final List<Entry> entries;
    private final int boardWidth = GameSettings.screenWidth;
    private final int boardHeight = GameSettings.screenHeight;
    private int selected = 0;
    private int speedIndex = 1;
    private boolean paused = false;
    private long seed = new Random().nextLong();
    private double pendingSteps = 0;
    private int finishedMs = 0;
    private SnakeSimulator game;

    public Replay(List<Entry> entries) {
        this.entries = entries;
        setPreferredSize(new Dimension(boardWidth, boardHeight + HEADER_HEIGHT));
        setBackground(new Color(30, 32, 36));
        setFocusable(true);
        addKeyListener(new KeyAdapter() {
            @Override
            public void keyPressed(KeyEvent e) {
                handleKey(e.getKeyCode());
            }
        });
        restart();
    }

    // 種子相同時，每一代都從同一組隨機數開始，比較起來才公平
    private void restart() {
        game = new SnakeSimulator(boardWidth, boardHeight, new Random(seed));
        game.reset();
        pendingSteps = 0;
        finishedMs = 0;
    }

    private void handleKey(int key) {
        if (key == KeyEvent.VK_LEFT || key == KeyEvent.VK_RIGHT) {
            int step = key == KeyEvent.VK_RIGHT ? 1 : -1;
            selected = Math.floorMod(selected + step, entries.size());
            restart();
        } else if (key == KeyEvent.VK_UP) {
            speedIndex = Math.min(SPEEDS.length - 1, speedIndex + 1);
        } else if (key == KeyEvent.VK_DOWN) {
            speedIndex = Math.max(0, speedIndex - 1);
        } else if (key == KeyEvent.VK_SPACE) {
            paused = !paused;
        } else if (key == KeyEvent.VK_R) {
            seed = new Random().nextLong();
            restart();
        } else if (key == KeyEvent.VK_ESCAPE) {
            System.exit(0);
        }
        repaint();
    }

    private boolean isFinished() {
        return !game.isRunning() || game.getStepsSinceFood() >= boardWidth + boardHeight;
    }

    private void tick() {
        if (paused) return;
        if (isFinished()) {
            finishedMs += TICK_MS;
            if (finishedMs >= RESTART_DELAY_MS) restart();
        } else {
            pendingSteps += SPEEDS[speedIndex] * TICK_MS / 1000.0;
            while (pendingSteps >= 1 && !isFinished()) {
                game.step(entries.get(selected).ai);
                pendingSteps--;
            }
        }
        repaint();
    }

    private String endReason() {
        Point head = game.getSnakeBody().get(0);
        if (head.x < 0 || head.x >= boardWidth || head.y < 0 || head.y >= boardHeight) return "撞牆";
        if (game.isRunning()) return "一直繞圈，太久沒吃到食物";
        if (game.isBoardFull()) return "填滿整個畫面！";
        return "撞到自己";
    }

    @Override
    protected void paintComponent(Graphics graphics) {
        super.paintComponent(graphics);
        Graphics2D g = (Graphics2D) graphics.create();
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        drawHeader(g);

        // 棋盤等比例縮放並置中
        double scale = Math.min(getWidth() / (double) boardWidth,
                (getHeight() - HEADER_HEIGHT) / (double) boardHeight);
        g.translate((getWidth() - boardWidth * scale) / 2, HEADER_HEIGHT);
        g.scale(scale, scale);
        g.setClip(0, 0, boardWidth, boardHeight);
        drawBoard(g);
        g.dispose();
    }

    private void drawHeader(Graphics2D g) {
        Entry entry = entries.get(selected);
        // 世代列表，目前選到的那一代會標示出來
        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 16));
        int x = 12;
        for (int i = 0; i < entries.size(); i++) {
            String label = "第 " + entries.get(i).generation + " 代";
            int width = g.getFontMetrics().stringWidth(label) + 16;
            if (i == selected) {
                g.setColor(new Color(45, 180, 0));
                g.fillRoundRect(x, 8, width, 26, 8, 8);
            }
            g.setColor(i == selected ? Color.white : Color.lightGray);
            g.drawString(label, x + 8, 27);
            x += width + 4;
        }

        g.setColor(Color.white);
        g.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 15));
        g.drawString(String.format("這場吃到 %d 顆　　平均 %.1f 顆　　每秒 %d 步%s",
                game.getScore(), entry.averageScore, SPEEDS[speedIndex], paused ? "　　暫停中" : ""), 14, 53);
        g.setColor(Color.gray);
        g.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 13));
        g.drawString("← → 切換世代　 ↑ ↓ 調整速度　 空白鍵 暫停　 R 換一組食物　 ESC 離開", 14, 74);
    }

    private void drawBoard(Graphics2D g) {
        int unit = GameSettings.UNIT_SIZE;
        g.setColor(Color.white);
        g.fillRect(0, 0, boardWidth, boardHeight);
        g.setColor(new Color(10, 10, 10, 30));
        for (int x = 0; x <= boardWidth; x += unit) g.drawLine(x, 0, x, boardHeight);
        for (int y = 0; y <= boardHeight; y += unit) g.drawLine(0, y, boardWidth, y);

        // 用連續的線條畫身體，貼在一起時也看得出走過的路線
        List<Point> body = game.getSnakeBody();
        g.setColor(new Color(45, 180, 0));
        g.setStroke(new BasicStroke(unit * 0.7f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
        for (int i = 1; i < body.size(); i++) {
            Point a = body.get(i - 1);
            Point b = body.get(i);
            g.drawLine(a.x + unit / 2, a.y + unit / 2, b.x + unit / 2, b.y + unit / 2);
        }
        Point head = body.get(0);
        g.setColor(new Color(0, 95, 30));
        g.fillOval(head.x + 2, head.y + 2, unit - 4, unit - 4);
        Point food = game.getFood();
        g.setColor(Color.red);
        g.fillOval(food.x + 3, food.y + 3, unit - 6, unit - 6);

        if (isFinished()) {
            String text = endReason();
            g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 30));
            int width = g.getFontMetrics().stringWidth(text);
            g.setColor(new Color(0, 0, 0, 180));
            g.fillRoundRect((boardWidth - width) / 2 - 20, boardHeight / 2 - 36, width + 40, 56, 12, 12);
            g.setColor(Color.white);
            g.drawString(text, (boardWidth - width) / 2, boardHeight / 2 + 3);
        }
    }

    // 讀取 history 資料夾裡的各代紀錄
    private static List<Entry> loadEntries(Path directory) throws IOException {
        List<Entry> entries = new ArrayList<>();
        for (String line : Files.readAllLines(directory.resolve(GeneticAlgorithmAI.HISTORY_INDEX))) {
            String[] columns = line.split(",");
            if (columns[0].equals("generation")) continue; // 標題列
            int generation = Integer.parseInt(columns[0]);
            NeuralNetworkAI ai = new NeuralNetworkAI(
                    directory.resolve(GeneticAlgorithmAI.historyFileName(generation)).toString());
            if (ai.isLoaded()) {
                entries.add(new Entry(generation, Double.parseDouble(columns[1]), ai));
            }
        }
        return entries;
    }

    public static void main(String[] args) throws IOException {
        GameSettings.loadSettings();
        Path directory = Path.of(GeneticAlgorithmAI.HISTORY_DIR);
        List<Entry> entries = Files.exists(directory.resolve(GeneticAlgorithmAI.HISTORY_INDEX))
                ? loadEntries(directory) : new ArrayList<>();
        if (entries.isEmpty()) {
            System.err.println("找不到可用的世代紀錄，請先執行：java -cp out Train --history");
            return;
        }

        SwingUtilities.invokeLater(() -> {
            Replay replay = new Replay(entries);
            JFrame frame = new JFrame("各代回放");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.add(replay);
            frame.pack();
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
            replay.requestFocusInWindow();
            new Timer(TICK_MS, e -> replay.tick()).start();
        });
    }
}
