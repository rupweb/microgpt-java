import java.util.List;

public final class MicroGptTest {
    public static void main(String[] args) {
        MicroGpt.Config config = new MicroGpt.Config(1, 8, 8, 2, 0.01, 0.85, 0.99, 1e-8, 8, 0.7);
        List<String> docs = List.of("ada", "bob", "cora", "dora");
        MicroGpt model = new MicroGpt(config, docs, 42L, false);

        double firstLoss = model.trainStep(0);
        if (!Double.isFinite(firstLoss) || firstLoss <= 0.0) {
            throw new AssertionError("expected first training loss to be finite and positive, got " + firstLoss);
        }

        double lastLoss = firstLoss;
        for (int step = 1; step < config.numSteps; step++) {
            lastLoss = model.trainStep(step);
            if (!Double.isFinite(lastLoss) || lastLoss <= 0.0) {
                throw new AssertionError("expected training loss to stay finite and positive, got " + lastLoss);
            }
        }

        List<String> samples = model.sample(5, config.temperature);
        if (samples.size() != 5) {
            throw new AssertionError("expected 5 samples, got " + samples.size());
        }

        for (String sample : samples) {
            if (sample.length() > config.blockSize) {
                throw new AssertionError("sample exceeded block size: " + sample);
            }
            if (!model.containsOnlyKnownChars(sample)) {
                throw new AssertionError("sample contained unknown chars: " + sample);
            }
        }

        System.out.println("MicroGpt smoke test passed. firstLoss=" + firstLoss + ", lastLoss=" + lastLoss);
    }
}
