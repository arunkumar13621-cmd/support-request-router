package router;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Prepares a message in exactly the same way as python/text.py. */
final class Text {
    private Text() {}

    static List<String> words(String text) {
        String clean = text.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", " ").trim();
        return clean.isEmpty() ? List.of() : List.of(clean.split(" "));
    }

    /** Runs of 2 to 5 characters inside each word, with a space marking the word's edges. */
    static List<String> pieces(List<String> words) {
        List<String> out = new ArrayList<>();
        for (String word : words) {
            String w = " " + word + " ";
            for (int n = 2; n <= 5; n++) {
                if (w.length() <= n) {
                    out.add(w);
                    break;
                }
                for (int i = 0; i + n <= w.length(); i++) out.add(w.substring(i, i + n));
            }
        }
        return out;
    }
}
