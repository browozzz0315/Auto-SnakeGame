import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.stream.IntStream;

public class GeneticAlgorithmAI {

    private static final String GENE_FILE = "best_genes.txt";
    private static final String LOG_FILE = "training_log.txt";

    // 各代紀錄 (給 Replay 使用)
    static final String HISTORY_DIR = "history";
    static final String HISTORY_INDEX = "index.csv";
    private static final List<Integer> HISTORY_GENERATIONS = List.of(1, 5, 10, 20, 50, 100);

    private static final int POPULATION_SIZE = 250; // 族群大小
    private static final double MUTATION_RATE = 0.1; //通常突變率會設定在 1% 到 5% (0.01 ~ 0.05) 之間。過高的突變率會讓演算法難以收斂到最佳解；過低則可能陷入局部最優解
    private static final int MAX_GENERATIONS = 100; // 最大世代數
    private static final int ELITE_COUNT = (int) (POPULATION_SIZE * 0.1); // 保留前 10% 的精英。這是一個非常標準且有效的做法（稱為「精英主義」），可以確保每一代的最優個體不會因為交叉或突變而丟失。

    private static final int GAMES_PER_INDIVIDUAL = 3; // 每個個體玩幾場取平均，降低運氣的影響
    private static final int VALIDATION_INTERVAL = 5;  // 每隔幾代驗證一次
    private static final int VALIDATION_CANDIDATES = 5; // 每次驗證前幾名
    private static final int VALIDATION_GAMES = 40;    // 驗證時每個候選者玩幾場

    private static final double FOOD_REWARD = 100.0; // 每吃到一顆食物的得分
    // 每走一步的扣分，只用來在食物數接近時分高下。太高的話，長蛇吃一顆要走很多步，會變成吃越多越不划算
    private static final double STEP_PENALTY = 0.1;

    private final Random random = new Random();
    // 訓練好的最佳基因，以及它在驗證賽的成績
    private double[] bestGenes;
    private Validation best;
    private final int width;
    private final int height;

    public GeneticAlgorithmAI(int width, int height) {
        // 注意：建構子中不再進行訓練，它只負責初始化
        this.width = width;
        this.height = height;
    }

    //  支援儲存和載入基因，並將輸出轉為日誌檔案，同時在訓練中途也能夠記錄進度。
    public void startTraining() {
        writeToLog("AI Training started...");
        Individual[] population = initializePopulation();

        // 嘗試從檔案載入上次訓練的進度
        double[] loadedGenes = loadGenes();
        if (loadedGenes != null) {
            // 用舊模型的變種組成族群，從現有的程度繼續進步，而不是重新學起
            population[0].genes = loadedGenes;
            for (int i = 1; i < POPULATION_SIZE; i++) {
                population[i].genes = loadedGenes.clone();
                mutate(population[i]);
            }
            // 先替舊模型評分，新模型必須贏過它才能覆蓋存檔
            bestGenes = loadedGenes;
            best = validate(loadedGenes);
            report("Resuming from saved model: " + best);
        }

        for (int generation = 1; generation <= MAX_GENERATIONS; generation++) {
            evaluatePopulation(population);
            Arrays.sort(population, Comparator.comparingDouble(Individual::getFitness).reversed());
            writeToLog("Generation " + generation + " - Best Fitness: " + population[0].getFitness());

            if (generation % VALIDATION_INTERVAL == 0) {
                updateBest(population, generation);
            }

            population = createNextGeneration(population);
        }

        report("AI Training Finished. Best: " + best + " (saved to " + GENE_FILE + ")");
    }

    // 從零開始訓練，並存下指定世代最強的蛇。不會讀取或覆蓋 best_genes.txt
    public void recordHistory() throws IOException {
        Files.createDirectories(Path.of(HISTORY_DIR));
        StringBuilder index = new StringBuilder("generation,averageScore,stepsPerFood\n");
        Individual[] population = initializePopulation();
        // 第 0 代：完全沒訓練過的隨機蛇
        saveHistory(0, population[0].getGenes(), validate(population[0].getGenes()), index);

        for (int generation = 1; generation <= MAX_GENERATIONS; generation++) {
            evaluatePopulation(population);
            Arrays.sort(population, Comparator.comparingDouble(Individual::getFitness).reversed());

            if (HISTORY_GENERATIONS.contains(generation)) {
                // 前幾名多玩幾場，選出真正最強的那條
                double[] strongest = null;
                Validation strongestResult = null;
                for (int i = 0; i < VALIDATION_CANDIDATES; i++) {
                    Validation result = validate(population[i].getGenes());
                    if (strongestResult == null || result.fitness > strongestResult.fitness) {
                        strongest = population[i].getGenes();
                        strongestResult = result;
                    }
                }
                saveHistory(generation, strongest, strongestResult, index);
            }
            population = createNextGeneration(population);
        }
    }

    private void saveHistory(int generation, double[] genes, Validation result, StringBuilder index) throws IOException {
        NeuralNetwork network = new NeuralNetwork(GameSettings.NUM_INPUTS, GameSettings.NUM_HIDDEN, GameSettings.NUM_OUTPUTS);
        network.setGenome(genes);
        network.saveToFile(Path.of(HISTORY_DIR, historyFileName(generation)).toString());
        index.append(String.format(Locale.ROOT, "%d,%.1f,%.1f%n", generation, result.averageScore, result.stepsPerFood));
        Files.writeString(Path.of(HISTORY_DIR, HISTORY_INDEX), index);
        System.out.println("Generation " + generation + ": " + result);
    }

    static String historyFileName(int generation) {
        return String.format("gen_%03d.txt", generation);
    }

    // 保留精英，其餘由交叉與突變產生
    private Individual[] createNextGeneration(Individual[] population) {
        Individual[] nextPopulation = new Individual[POPULATION_SIZE];
        for (int i = 0; i < ELITE_COUNT; i++) {
            nextPopulation[i] = population[i];
        }
        for (int i = ELITE_COUNT; i < POPULATION_SIZE; i++) {
            Individual parent1 = selectParent(population);
            Individual parent2 = selectParent(population);
            nextPopulation[i] = crossover(parent1, parent2);
            mutate(nextPopulation[i]);
        }
        return nextPopulation;
    }

    // 訓練時的適應度帶有運氣成分，所以讓前幾名多玩幾場，平均成績真的更高才存檔
    private void updateBest(Individual[] population, int generation) {
        for (int i = 0; i < VALIDATION_CANDIDATES; i++) {
            Validation result = validate(population[i].getGenes());
            if (best == null || result.fitness > best.fitness) {
                best = result;
                bestGenes = population[i].getGenes();
                saveBestGenes();
                report("Generation " + generation + " - New best: " + best);
            }
        }
    }

    // 使用與正式遊戲相同的步數上限，統計多場的平均成績
    private Validation validate(double[] genes) {
        SnakeSimulator.SimulationResult[] results = IntStream.range(0, VALIDATION_GAMES).parallel()
                .mapToObj(i -> new SnakeSimulator(width, height).run(new NeuralNetworkAI(genes), width + height))
                .toArray(SnakeSimulator.SimulationResult[]::new);
        return new Validation(results);
    }

    private static double fitnessOf(SnakeSimulator.SimulationResult result) {
        return result.score * FOOD_REWARD - result.steps * STEP_PENALTY;
    }

    // 一個模型在驗證賽的成績
    private static class Validation {
        final double fitness;
        final double averageScore;
        final double stepsPerFood;

        Validation(SnakeSimulator.SimulationResult[] results) {
            double totalFitness = 0;
            double totalScore = 0;
            double totalSteps = 0;
            for (SnakeSimulator.SimulationResult result : results) {
                totalFitness += fitnessOf(result);
                totalScore += result.score;
                totalSteps += result.steps;
            }
            fitness = totalFitness / results.length;
            averageScore = totalScore / results.length;
            stepsPerFood = totalSteps / Math.max(1, totalScore);
        }

        @Override
        public String toString() {
            return String.format("average score %.1f, steps per food %.1f", averageScore, stepsPerFood);
        }
    }

    private Individual[] initializePopulation() {
        Individual[] population = new Individual[POPULATION_SIZE];
        for (int i = 0; i < POPULATION_SIZE; i++) {
            population[i] = new Individual(GameSettings.GENE_SIZE);
            // *** 為新個體隨機化基因 ***
            for (int j = 0; j < GameSettings.GENE_SIZE; j++) {
                // 隨機數介於 -1.0 到 1.0 之間
                population[i].genes[j] = random.nextDouble() * 2 - 1;
            }
        }
        return population;
    }

    // 根據模擬結果計算個體的適應度 (每個個體互不影響，可以平行計算)
    private void evaluatePopulation(Individual[] population) {
        // 訓練時用較短的步數上限 (格子數的一半)，讓繞圈的蛇早點結束
        int maxSteps = (width / GameSettings.UNIT_SIZE) * (height / GameSettings.UNIT_SIZE) / 2;

        Arrays.stream(population).parallel().forEach(individual -> {
            AI_Decision_Maker ai = new NeuralNetworkAI(individual.getGenes());
            SnakeSimulator simulator = new SnakeSimulator(width, height);
            double total = 0;
            for (int i = 0; i < GAMES_PER_INDIVIDUAL; i++) {
                total += fitnessOf(simulator.run(ai, maxSteps));
            }
            individual.setFitness(total / GAMES_PER_INDIVIDUAL);
        });
    }

    // ============== 改進的選擇機制 ==============
    private Individual selectParent(Individual[] population) {
        // 使用錦標賽選擇，但增加多樣性
        Individual best = null;
        int tournamentSize = Math.max(3, POPULATION_SIZE / 20); // 動態錦標賽大小

        for (int i = 0; i < tournamentSize; i++) {
            Individual contender = population[random.nextInt(POPULATION_SIZE)];
            if (best == null || contender.getFitness() > best.getFitness()) {
                best = contender;
            }
        }
        return best;
    }

    // ============== 改進的交叉機制 ==============
    private Individual crossover(Individual parent1, Individual parent2) {
        Individual child = new Individual(GameSettings.GENE_SIZE);

        // 使用多點交叉而非單點交叉
        for (int i = 0; i < GameSettings.GENE_SIZE; i++) {
            if (random.nextDouble() < 0.5) {
                child.genes[i] = parent1.genes[i];
            } else {
                child.genes[i] = parent2.genes[i];
            }

            // 小幅度的隨機擾動，增加探索性
            if (random.nextDouble() < 0.1) {
                child.genes[i] += (random.nextGaussian() * 0.1);
                child.genes[i] = Math.max(-1.0, Math.min(1.0, child.genes[i])); // 限制範圍
            }
        }

        return child;
    }

    // ============== 改進的突變機制 ==============
    private void mutate(Individual individual) {
        // 自適應突變率
        double adaptiveMutationRate = MUTATION_RATE;

        for (int i = 0; i < GameSettings.GENE_SIZE; i++) {
            if (random.nextDouble() < adaptiveMutationRate) {
                // 使用高斯突變而非均勻突變
                double mutation = random.nextGaussian() * 0.2; // 標準差為0.2
                individual.genes[i] += mutation;
                individual.genes[i] = Math.max(-1.0, Math.min(1.0, individual.genes[i])); // 限制範圍
            }
        }
    }

    private double[] loadGenes() {
        NeuralNetwork nn = NeuralNetwork.loadFromFile(GENE_FILE, GameSettings.NUM_INPUTS, GameSettings.NUM_HIDDEN, GameSettings.NUM_OUTPUTS);
        return (nn != null) ? nn.getGenome() : null;
    }

    // 將最佳基因儲存到檔案中
    private void saveBestGenes() {
        if (bestGenes != null) {
            // 根據您的神經網路結構，建立一個新的 NeuralNetwork 實例
            NeuralNetwork bestAI = new NeuralNetwork(GameSettings.NUM_INPUTS, GameSettings.NUM_HIDDEN, GameSettings.NUM_OUTPUTS);
            // 將最佳基因設定為此神經網路的基因組
            bestAI.setGenome(bestGenes);
            // 呼叫實例方法來儲存檔案
            bestAI.saveToFile(GENE_FILE);
        }
    }

    private void report(String message) {
        System.out.println(message);
        writeToLog(message);
    }

    private void writeToLog(String message) {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(LOG_FILE, true))) {
            writer.write(message);
            writer.newLine();
        } catch (IOException e) {
            System.err.println("Error writing to log file: " + e.getMessage());
        }
    }

}