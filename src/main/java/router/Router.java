package router;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Runs the network trained in Python. It never changes after loading, so many requests can share it. */
final class Router {
    /** What the caller gets back. "automatic" is false when a person should read the message. */
    record Answer(String topic, String team, double confidence, boolean automatic) {}

    private final String[] topics, teams;
    private final double threshold;
    private final Map<String, Integer> pieceIds = new HashMap<>(), wordIds = new HashMap<>();
    private final float[][] piece, word, hidden, out;
    private final float[] hiddenBias, outBias;

    Router(Path folder) throws IOException {
        JsonNode m = new ObjectMapper().readTree(folder.resolve("model.json").toFile());
        topics = strings(m.get("topics"));
        teams = strings(m.get("teams"));
        threshold = m.get("threshold").asDouble();
        for (JsonNode p : m.get("pieces")) pieceIds.put(p.asText(), pieceIds.size());
        for (JsonNode w : m.get("words")) wordIds.put(w.asText(), wordIds.size());
        FloatBuffer b = ByteBuffer.wrap(Files.readAllBytes(folder.resolve("weights.bin"))).asFloatBuffer();
        JsonNode s = m.get("shapes");
        piece = matrix(b, s.get(0));
        word = matrix(b, s.get(1));
        hidden = matrix(b, s.get(2));
        hiddenBias = row(b, s.get(3).get(0).asInt());
        out = matrix(b, s.get(4));
        outBias = row(b, s.get(5).get(0).asInt());
        if (b.hasRemaining() || piece.length != pieceIds.size() || word.length != wordIds.size() || out.length != topics.length)
            throw new IOException("model.json and weights.bin do not belong together");
    }

    int topicCount() {
        return topics.length;
    }

    Answer route(String text) {
        List<String> words = Text.words(text);
        float[] x = new float[piece[0].length + word[0].length];
        int known = add(Text.pieces(words), pieceIds, piece, x, 0) + add(words, wordIds, word, x, piece[0].length);
        if (known == 0) return new Answer(null, null, 0, false);     // nothing the model has ever seen
        float[] h = multiply(hidden, x, hiddenBias);
        for (int i = 0; i < h.length; i++) h[i] = Math.max(0, h[i]);
        float[] score = multiply(out, h, outBias);
        int best = 0;
        for (int i = 1; i < score.length; i++) if (score[i] > score[best]) best = i;
        double sum = 0;
        for (float v : score) sum += Math.exp(v - score[best]);
        return new Answer(topics[best], teams[best], 1 / sum, 1 / sum >= threshold);
    }

    /** Adds up the vectors of the known tokens and divides by the square root of how many there were. */
    private static int add(List<String> tokens, Map<String, Integer> ids, float[][] vectors, float[] x, int at) {
        int n = 0;
        for (String t : tokens) {
            Integer id = ids.get(t);
            if (id == null) continue;
            n++;
            float[] v = vectors[id];
            for (int i = 0; i < v.length; i++) x[at + i] += v[i];
        }
        float scale = (float) (1 / Math.sqrt(Math.max(1, n)));
        for (int i = 0; i < vectors[0].length; i++) x[at + i] *= scale;
        return n;
    }

    private static float[] multiply(float[][] m, float[] x, float[] bias) {
        float[] y = new float[m.length];
        for (int i = 0; i < m.length; i++) {
            float s = bias[i];
            for (int j = 0; j < x.length; j++) s += m[i][j] * x[j];
            y[i] = s;
        }
        return y;
    }

    private static float[][] matrix(FloatBuffer b, JsonNode shape) {
        float[][] m = new float[shape.get(0).asInt()][];
        for (int i = 0; i < m.length; i++) m[i] = row(b, shape.get(1).asInt());
        return m;
    }

    private static float[] row(FloatBuffer b, int n) {
        float[] r = new float[n];
        b.get(r);
        return r;
    }

    private static String[] strings(JsonNode a) {
        String[] s = new String[a.size()];
        for (int i = 0; i < s.length; i++) s[i] = a.get(i).asText();
        return s;
    }
}
