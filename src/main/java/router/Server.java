package router;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.Executors;

/** REST service: GET /health and POST /route with {"text": "..."}. Message text is never logged. */
public final class Server {
    static final int MAX_TEXT = 2000, MAX_BODY = 16_384;
    private static final ObjectMapper JSON = new ObjectMapper();

    private Server() {}

    public static void main(String[] args) throws IOException {
        int port = Integer.parseInt(System.getenv().getOrDefault("PORT", "8080"));
        start(port, new Router(Path.of(System.getenv().getOrDefault("MODEL_DIR", "model"))));
        System.out.println("Listening on port " + port);
    }

    static HttpServer start(int port, Router router) throws IOException {
        System.setProperty("sun.net.httpserver.nodelay", "true");     // otherwise small replies wait about 40 ms
        HttpServer server = HttpServer.create(new InetSocketAddress(port), 0);
        server.createContext("/health", x -> answer(x, "/health", "GET", () -> Map.of("status", "ok", "topics", router.topicCount())));
        server.createContext("/route", x -> answer(x, "/route", "POST", () -> router.route(text(x))));
        server.createContext("/", x -> send(x, 404, Map.of("error", "not found")));
        server.setExecutor(Executors.newFixedThreadPool(8));
        server.start();
        return server;
    }

    private interface Work {
        Object run() throws IOException;
    }

    private static final class BadRequest extends RuntimeException {
        final int status;

        BadRequest(int status, String message) {
            super(message);
            this.status = status;
        }
    }

    private static void answer(HttpExchange x, String path, String method, Work work) throws IOException {
        try {
            if (!x.getRequestURI().getPath().equals(path)) throw new BadRequest(404, "not found");
            if (!x.getRequestMethod().equals(method)) throw new BadRequest(405, "use " + method);
            send(x, 200, work.run());
        } catch (BadRequest e) {
            send(x, e.status, Map.of("error", e.getMessage()));
        } catch (RuntimeException e) {
            System.err.println("Request failed: " + e.getClass().getSimpleName());
            send(x, 500, Map.of("error", "internal error"));
        }
    }

    private static String text(HttpExchange x) throws IOException {
        byte[] body = x.getRequestBody().readNBytes(MAX_BODY + 1);
        if (body.length > MAX_BODY) throw new BadRequest(413, "request is too large");
        JsonNode text;
        try {
            JsonNode json = JSON.readTree(body);
            text = json == null ? null : json.get("text");
        } catch (JsonProcessingException e) {
            throw new BadRequest(400, "body must be JSON");
        }
        if (text == null || !text.isTextual() || text.asText().isBlank()) throw new BadRequest(400, "text is required");
        if (text.asText().length() > MAX_TEXT) throw new BadRequest(400, "text is longer than " + MAX_TEXT + " characters");
        return text.asText();
    }

    private static void send(HttpExchange x, int status, Object value) throws IOException {
        byte[] body = JSON.writeValueAsBytes(value);
        x.getResponseHeaders().set("Content-Type", "application/json");
        x.sendResponseHeaders(status, body.length);
        try (var out = x.getResponseBody()) {
            out.write(body);
        }
    }
}
