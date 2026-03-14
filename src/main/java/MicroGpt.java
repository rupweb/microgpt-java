import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;

public final class MicroGpt {
    static final String INPUT_URL = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";

    public static void main(String[] args) throws Exception {
        Config config = Config.defaultConfig();
        List<String> docs = loadDocs(Path.of("input.txt"));
        MicroGpt model = new MicroGpt(config, docs, 42L, true);
        System.out.println("num docs: " + model.docs.size());
        System.out.println("vocab size: " + model.vocabSize);
        System.out.println("num params: " + model.params.size());

        for (int step = 0; step < config.numSteps; step++) {
            double loss = model.trainStep(step);
            System.out.printf(Locale.US,
                    "step %4d / %4d | loss %.4f\r",
                    step + 1, config.numSteps, loss);
        }

        System.out.println("\n--- inference (new, hallucinated names) ---");
        List<String> samples = model.sample(20, config.temperature);
        for (int i = 0; i < samples.size(); i++) {
            System.out.printf("sample %2d: %s%n", i + 1, samples.get(i));
        }
    }

    final Config config;
    final Random rng;
    final List<String> docs;
    final List<Character> uchars;
    final Map<Character, Integer> stoi;
    final int bos;
    final int vocabSize;
    final Map<String, Value[][]> stateDict;
    final List<Value> params;
    final double[] m;
    final double[] v;

    MicroGpt(Config config, List<String> rawDocs, long seed, boolean shuffleDocs) {
        this.config = config;
        this.rng = new Random(seed);
        this.docs = new ArrayList<>(rawDocs);
        if (shuffleDocs) {
            Collections.shuffle(this.docs, rng);
        }

        Set<Character> charset = new HashSet<>();
        for (String doc : this.docs) {
            for (int i = 0; i < doc.length(); i++) {
                charset.add(doc.charAt(i));
            }
        }
        this.uchars = new ArrayList<>(charset);
        this.uchars.sort(Comparator.naturalOrder());

        this.stoi = new HashMap<>();
        for (int i = 0; i < uchars.size(); i++) {
            this.stoi.put(uchars.get(i), i);
        }

        this.bos = uchars.size();
        this.vocabSize = uchars.size() + 1;
        this.stateDict = new HashMap<>();
        this.params = new ArrayList<>();
        initModel();
        this.m = new double[params.size()];
        this.v = new double[params.size()];
    }

    double trainStep(int step) {
        String doc = docs.get(step % docs.size());
        int[] tokens = tokenize(doc);
        int n = Math.min(config.blockSize, tokens.length - 1);

        List<List<Value[]>> keys = initCache();
        List<List<Value[]>> values = initCache();
        List<Value> losses = new ArrayList<>();

        for (int posId = 0; posId < n; posId++) {
            int tokenId = tokens[posId];
            int targetId = tokens[posId + 1];
            Value[] logits = gpt(tokenId, posId, keys, values);
            Value[] probs = softmax(logits);
            losses.add(probs[targetId].log().neg());
        }

        Value loss = sum(losses).mul(1.0 / n);
        loss.backward();

        double lrT = config.learningRate * (1.0 - ((double) step / config.numSteps));
        for (int i = 0; i < params.size(); i++) {
            Value p = params.get(i);
            m[i] = config.beta1 * m[i] + (1.0 - config.beta1) * p.grad;
            v[i] = config.beta2 * v[i] + (1.0 - config.beta2) * p.grad * p.grad;
            double mHat = m[i] / (1.0 - Math.pow(config.beta1, step + 1));
            double vHat = v[i] / (1.0 - Math.pow(config.beta2, step + 1));
            p.data -= lrT * mHat / (Math.sqrt(vHat) + config.epsAdam);
            p.grad = 0.0;
        }

        return loss.data;
    }

    List<String> sample(int sampleCount, double temperature) {
        List<String> samples = new ArrayList<>();
        for (int sampleIdx = 0; sampleIdx < sampleCount; sampleIdx++) {
            List<List<Value[]>> keys = initCache();
            List<List<Value[]>> values = initCache();
            int tokenId = bos;
            StringBuilder sample = new StringBuilder();
            for (int posId = 0; posId < config.blockSize; posId++) {
                Value[] logits = gpt(tokenId, posId, keys, values);
                Value[] tempered = new Value[logits.length];
                for (int i = 0; i < logits.length; i++) {
                    tempered[i] = logits[i].div(temperature);
                }
                Value[] probs = softmax(tempered);
                tokenId = sampleIndex(probs);
                if (tokenId == bos) {
                    break;
                }
                sample.append(uchars.get(tokenId));
            }
            samples.add(sample.toString());
        }
        return samples;
    }

    boolean containsOnlyKnownChars(String sample) {
        for (int i = 0; i < sample.length(); i++) {
            if (!stoi.containsKey(sample.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    int[] tokenize(String doc) {
        int[] tokens = new int[doc.length() + 2];
        tokens[0] = bos;
        for (int i = 0; i < doc.length(); i++) {
            tokens[i + 1] = stoi.get(doc.charAt(i));
        }
        tokens[tokens.length - 1] = bos;
        return tokens;
    }

    private void initModel() {
        stateDict.clear();
        params.clear();

        stateDict.put("wte", matrix(vocabSize, config.nEmbd, 0.08));
        stateDict.put("wpe", matrix(config.blockSize, config.nEmbd, 0.08));
        stateDict.put("lm_head", matrix(vocabSize, config.nEmbd, 0.08));
        for (int i = 0; i < config.nLayer; i++) {
            stateDict.put("layer" + i + ".attn_wq", matrix(config.nEmbd, config.nEmbd, 0.08));
            stateDict.put("layer" + i + ".attn_wk", matrix(config.nEmbd, config.nEmbd, 0.08));
            stateDict.put("layer" + i + ".attn_wv", matrix(config.nEmbd, config.nEmbd, 0.08));
            stateDict.put("layer" + i + ".attn_wo", matrix(config.nEmbd, config.nEmbd, 0.08));
            stateDict.put("layer" + i + ".mlp_fc1", matrix(4 * config.nEmbd, config.nEmbd, 0.08));
            stateDict.put("layer" + i + ".mlp_fc2", matrix(config.nEmbd, 4 * config.nEmbd, 0.08));
        }

        for (Value[][] mat : stateDict.values()) {
            for (Value[] row : mat) {
                Collections.addAll(params, row);
            }
        }
    }

    private Value[][] matrix(int nout, int nin, double std) {
        Value[][] result = new Value[nout][nin];
        for (int i = 0; i < nout; i++) {
            for (int j = 0; j < nin; j++) {
                result[i][j] = new Value(rng.nextGaussian() * std);
            }
        }
        return result;
    }

    private List<List<Value[]>> initCache() {
        List<List<Value[]>> cache = new ArrayList<>();
        for (int i = 0; i < config.nLayer; i++) {
            cache.add(new ArrayList<>());
        }
        return cache;
    }

    private Value[] gpt(int tokenId, int posId, List<List<Value[]>> keys, List<List<Value[]>> values) {
        Value[] tokEmb = stateDict.get("wte")[tokenId];
        Value[] posEmb = stateDict.get("wpe")[posId];
        Value[] x = add(tokEmb, posEmb);
        x = rmsnorm(x);

        for (int li = 0; li < config.nLayer; li++) {
            Value[] xResidual = x;
            x = rmsnorm(x);
            Value[] q = linear(x, stateDict.get("layer" + li + ".attn_wq"));
            Value[] k = linear(x, stateDict.get("layer" + li + ".attn_wk"));
            Value[] v = linear(x, stateDict.get("layer" + li + ".attn_wv"));
            keys.get(li).add(k);
            values.get(li).add(v);

            Value[] xAttn = new Value[config.nEmbd];
            int offset = 0;
            for (int h = 0; h < config.nHead; h++) {
                int hs = h * config.headDim();
                Value[] qh = slice(q, hs, hs + config.headDim());

                Value[] attnLogits = new Value[keys.get(li).size()];
                for (int t = 0; t < keys.get(li).size(); t++) {
                    Value[] kh = slice(keys.get(li).get(t), hs, hs + config.headDim());
                    Value dot = new Value(0.0);
                    for (int j = 0; j < config.headDim(); j++) {
                        dot = dot.add(qh[j].mul(kh[j]));
                    }
                    attnLogits[t] = dot.div(Math.sqrt(config.headDim()));
                }

                Value[] attnWeights = softmax(attnLogits);
                for (int j = 0; j < config.headDim(); j++) {
                    Value headOut = new Value(0.0);
                    for (int t = 0; t < values.get(li).size(); t++) {
                        Value[] vh = slice(values.get(li).get(t), hs, hs + config.headDim());
                        headOut = headOut.add(attnWeights[t].mul(vh[j]));
                    }
                    xAttn[offset++] = headOut;
                }
            }

            x = linear(xAttn, stateDict.get("layer" + li + ".attn_wo"));
            x = add(x, xResidual);

            xResidual = x;
            x = rmsnorm(x);
            x = linear(x, stateDict.get("layer" + li + ".mlp_fc1"));
            for (int i = 0; i < x.length; i++) {
                x[i] = x[i].relu();
            }
            x = linear(x, stateDict.get("layer" + li + ".mlp_fc2"));
            x = add(x, xResidual);
        }

        return linear(x, stateDict.get("lm_head"));
    }

    private static Value[] linear(Value[] x, Value[][] w) {
        Value[] out = new Value[w.length];
        for (int i = 0; i < w.length; i++) {
            Value sum = new Value(0.0);
            for (int j = 0; j < x.length; j++) {
                sum = sum.add(w[i][j].mul(x[j]));
            }
            out[i] = sum;
        }
        return out;
    }

    private static Value[] softmax(Value[] logits) {
        double maxVal = Double.NEGATIVE_INFINITY;
        for (Value logit : logits) {
            maxVal = Math.max(maxVal, logit.data);
        }

        Value[] exps = new Value[logits.length];
        Value total = new Value(0.0);
        for (int i = 0; i < logits.length; i++) {
            exps[i] = logits[i].sub(maxVal).exp();
            total = total.add(exps[i]);
        }

        Value[] probs = new Value[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probs[i] = exps[i].div(total);
        }
        return probs;
    }

    private static Value[] rmsnorm(Value[] x) {
        Value ms = new Value(0.0);
        for (Value value : x) {
            ms = ms.add(value.mul(value));
        }
        ms = ms.mul(1.0 / x.length);
        Value scale = ms.add(1e-5).pow(-0.5);

        Value[] out = new Value[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = x[i].mul(scale);
        }
        return out;
    }

    private static Value[] add(Value[] a, Value[] b) {
        Value[] out = new Value[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i].add(b[i]);
        }
        return out;
    }

    private static Value[] slice(Value[] input, int start, int endExclusive) {
        Value[] out = new Value[endExclusive - start];
        System.arraycopy(input, start, out, 0, out.length);
        return out;
    }

    private static Value sum(List<Value> values) {
        Value total = new Value(0.0);
        for (Value value : values) {
            total = total.add(value);
        }
        return total;
    }

    private int sampleIndex(Value[] probs) {
        double target = rng.nextDouble();
        double cumulative = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cumulative += probs[i].data;
            if (target <= cumulative) {
                return i;
            }
        }
        return probs.length - 1;
    }

    static List<String> loadDocs(Path inputPath) throws IOException, InterruptedException {
        if (!Files.exists(inputPath)) {
            HttpClient client = HttpClient.newHttpClient();
            HttpRequest request = HttpRequest.newBuilder(URI.create(INPUT_URL)).build();
            HttpResponse<String> response =
                    client.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            Files.writeString(inputPath, response.body(), StandardCharsets.UTF_8);
        }

        List<String> docs = new ArrayList<>();
        for (String line : Files.readAllLines(inputPath, StandardCharsets.UTF_8)) {
            String stripped = line.strip();
            if (!stripped.isEmpty()) {
                docs.add(stripped);
            }
        }
        return docs;
    }

    static final class Config {
        final int nLayer;
        final int nEmbd;
        final int blockSize;
        final int nHead;
        final double learningRate;
        final double beta1;
        final double beta2;
        final double epsAdam;
        final int numSteps;
        final double temperature;

        Config(int nLayer, int nEmbd, int blockSize, int nHead,
               double learningRate, double beta1, double beta2,
               double epsAdam, int numSteps, double temperature) {
            this.nLayer = nLayer;
            this.nEmbd = nEmbd;
            this.blockSize = blockSize;
            this.nHead = nHead;
            this.learningRate = learningRate;
            this.beta1 = beta1;
            this.beta2 = beta2;
            this.epsAdam = epsAdam;
            this.numSteps = numSteps;
            this.temperature = temperature;
        }

        static Config defaultConfig() {
            return new Config(1, 16, 16, 4, 0.01, 0.85, 0.99, 1e-8, 1000, 0.5);
        }

        int headDim() {
            return nEmbd / nHead;
        }
    }

    static final class Value {
        double data;
        double grad;
        final List<Value> children;
        final List<Double> localGrads;

        Value(double data) {
            this(data, List.of(), List.of());
        }

        Value(double data, List<Value> children, List<Double> localGrads) {
            this.data = data;
            this.grad = 0.0;
            this.children = children;
            this.localGrads = localGrads;
        }

        Value add(Value other) {
            return new Value(data + other.data, List.of(this, other), List.of(1.0, 1.0));
        }

        Value add(double other) {
            return add(new Value(other));
        }

        Value sub(Value other) {
            return add(other.neg());
        }

        Value sub(double other) {
            return add(-other);
        }

        Value mul(Value other) {
            return new Value(data * other.data, List.of(this, other), List.of(other.data, this.data));
        }

        Value mul(double other) {
            return mul(new Value(other));
        }

        Value div(Value other) {
            return mul(other.pow(-1.0));
        }

        Value div(double other) {
            return mul(1.0 / other);
        }

        Value pow(double exponent) {
            return new Value(
                    Math.pow(data, exponent),
                    List.of(this),
                    List.of(exponent * Math.pow(data, exponent - 1.0)));
        }

        Value log() {
            return new Value(Math.log(data), List.of(this), List.of(1.0 / data));
        }

        Value exp() {
            double out = Math.exp(data);
            return new Value(out, List.of(this), List.of(out));
        }

        Value relu() {
            return new Value(Math.max(0.0, data), List.of(this), List.of(data > 0.0 ? 1.0 : 0.0));
        }

        Value neg() {
            return mul(-1.0);
        }

        void backward() {
            List<Value> topo = new ArrayList<>();
            Set<Value> visited = Collections.newSetFromMap(new IdentityHashMap<>());
            buildTopo(this, visited, topo);
            grad = 1.0;
            for (int i = topo.size() - 1; i >= 0; i--) {
                Value value = topo.get(i);
                for (int j = 0; j < value.children.size(); j++) {
                    Value child = value.children.get(j);
                    double localGrad = value.localGrads.get(j);
                    child.grad += localGrad * value.grad;
                }
            }
        }

        private static void buildTopo(Value value, Set<Value> visited, List<Value> topo) {
            if (!visited.add(value)) {
                return;
            }
            for (Value child : value.children) {
                buildTopo(child, visited, topo);
            }
            topo.add(value);
        }
    }
}
