package router;

import static org.junit.jupiter.api.Assertions.*;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class RouterTest {
    static final ObjectMapper JSON = new ObjectMapper();
    static final HttpClient CLIENT = HttpClient.newHttpClient();
    static Router router;
    static HttpServer server;

    @BeforeAll
    static void start() throws IOException {
        router = new Router(Path.of("model"));
        server = Server.start(0, router);
    }

    @AfterAll
    static void stop() {
        server.stop(0);
    }

    static HttpResponse<String> call(String method, String path, String body) throws Exception {
        var uri = URI.create("http://127.0.0.1:" + server.getAddress().getPort() + path);
        return CLIENT.send(HttpRequest.newBuilder(uri).method(method, HttpRequest.BodyPublishers.ofString(body)).build(),
                HttpResponse.BodyHandlers.ofString());
    }

    @Test
    void cutsWordsLikePython() {
        assertEquals(List.of("isn", "t", "my", "card", "here"), Text.words("  Isn't my CARD here?! "));
        assertEquals(List.of(" a", "a ", " a "), Text.pieces(List.of("a")));
        assertEquals(List.of(" p", "pi", "in", "n ", " pi", "pin", "in ", " pin", "pin ", " pin "), Text.pieces(List.of("pin")));
    }

    @Test
    void givesTheSameAnswersAsPython() throws IOException {
        JsonNode all = JSON.readTree(Path.of("model", "python_answers.json").toFile());
        double worst = 0;
        int empty = 0;
        for (JsonNode a : all) {
            var j = router.route(a.get("text").asText());
            if (j.topic() == null) {     // no known word at all: Java hands it over instead of guessing
                empty++;
                continue;
            }
            assertEquals(a.get("topic").asText(), j.topic(), a.get("text").asText());
            worst = Math.max(worst, Math.abs(a.get("confidence").asDouble() - j.confidence()));
        }
        System.out.printf("Checked %d messages, %d with no known word, largest confidence gap %.2e%n", all.size(), empty, worst);
        assertTrue(empty <= 5);
        assertTrue(worst < 1e-4);
    }

    @Test
    void routesAClearRequestAndKeepsUnclearOnesForAPerson() throws Exception {
        JsonNode a = JSON.readTree(call("POST", "/route", "{\"text\":\"I lost my card, please block it\"}").body());
        assertEquals("Cards", a.get("team").asText());
        assertTrue(a.get("automatic").asBoolean());
        assertFalse(router.route("???").automatic());
        assertFalse(router.route("\u4f60\u597d").automatic());
    }

    @Test
    void rejectsBadRequests() throws Exception {
        assertEquals(200, call("GET", "/health", "").statusCode());
        assertEquals(400, call("POST", "/route", "not json").statusCode());
        assertEquals(400, call("POST", "/route", "").statusCode());
        assertEquals(400, call("POST", "/route", "{\"text\":\"  \"}").statusCode());
        assertEquals(400, call("POST", "/route", "{\"text\":5}").statusCode());
        assertEquals(400, call("POST", "/route", "{\"text\":\"" + "a".repeat(2001) + "\"}").statusCode());
        assertEquals(413, call("POST", "/route", "{\"text\":\"" + "a".repeat(20000) + "\"}").statusCode());
        assertEquals(405, call("GET", "/route", "").statusCode());
        assertEquals(404, call("GET", "/routes", "").statusCode());
        assertEquals(404, call("GET", "/other", "").statusCode());
    }

    @Test
    void manyRequestsAtOnceGetTheRightAnswers() {
        String[] texts = {"I lost my card", "How do I change my PIN?", "My top up failed", "What is the exchange rate?"};
        var want = List.of(texts).stream().map(router::route).toList();
        IntStream.range(0, 2000).parallel().forEach(i -> assertEquals(want.get(i % 4), router.route(texts[i % 4])));
    }
}
