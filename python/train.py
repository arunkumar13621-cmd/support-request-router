import json, struct, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from text import MODEL, DATA, TEAM, clean, off_topic, pieces, splits, words

TARGET = 0.95       # accuracy wanted on the messages that are routed without a person
OFF_LIMIT = 0.05    # at most this share of off-topic messages may be routed without a person
torch.set_num_threads(2)
fit, valid, test, checks = splits()
topics = sorted(TEAM)
index = {t: i for i, t in enumerate(topics)}
Y = {n: d["category"].map(index).to_numpy() for n, d in (("fit", fit), ("valid", valid), ("test", test))}
T = {"fit": fit["text"].tolist(), "valid": valid["text"].tolist(), "test": test["text"].tolist()}
T["off_valid"], T["off"] = off_topic()
team = np.array([sorted(set(TEAM.values())).index(TEAM[t]) for t in topics])


SETS = ("valid", "test", "off_valid", "off")


def logistic(vec):
    x = vec.fit_transform(T["fit"])
    m = LogisticRegression(C=20, max_iter=500).fit(x, Y["fit"])
    return {k: m.predict_proba(vec.transform(T[k])) for k in SETS}


class Net(nn.Module):
    """Averages learned vectors for word pieces and ready-made vectors for whole words, then two layers."""
    def __init__(self, n_pieces, vectors, dim=200, hidden=512):
        super().__init__()
        self.piece = nn.EmbeddingBag(n_pieces, dim, mode="sum")
        self.word = nn.EmbeddingBag.from_pretrained(vectors, freeze=False, mode="sum")
        nn.init.normal_(self.piece.weight, 0, 0.1)
        self.hidden = nn.Linear(dim + vectors.shape[1], hidden)
        self.out = nn.Linear(hidden, len(topics))
        self.drop = nn.Dropout(0.5)

    def forward(self, p, po, w, wo, np_, nw):
        a = self.piece(p, po) / np_.sqrt()[:, None]
        b = self.word(w, wo) / nw.sqrt()[:, None]
        return self.out(self.drop(torch.relu(self.hidden(self.drop(torch.cat([a, b], 1))))))


z = np.load(DATA / "word_vectors.npz")
word_id = {w: i for i, w in enumerate(z["words"])}
vectors = z["vectors"].astype(np.float32)
vectors /= vectors.std()* 3
seen = {}
for t in T["fit"]:
    for p in set(pieces(t)):
        seen[p] = seen.get(p, 0) + 1
piece_id = {p: i for i, p in enumerate(sorted(p for p, c in seen.items() if c >= 2))}


def batch(texts):
    ps = [[piece_id[p] for p in pieces(t) if p in piece_id] for t in texts]
    ws = [[word_id[w] for w in words(t) if w in word_id] for t in texts]
    off = lambda x: torch.tensor(np.r_[0, np.cumsum([len(i) for i in x])[:-1]].astype(np.int64))
    flat = lambda x: torch.tensor([i for r in x for i in r], dtype=torch.long)
    size = lambda x: torch.tensor([max(1, len(i)) for i in x], dtype=torch.float)
    return flat(ps), off(ps), flat(ws), off(ws), size(ps), size(ws)


@torch.no_grad()
def predict(m, texts):
    m.eval()
    return torch.softmax(m(*batch(texts)), 1).numpy()


def neural(seed, epochs=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Net(len(piece_id), torch.tensor(vectors))
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.05)
    steps = epochs * (len(fit) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps + 1)
    y, best = torch.tensor(Y["fit"]), (0, None)
    for _ in range(epochs):
        m.train()
        for ids in np.array_split(rng.permutation(len(fit)), len(fit) // 64):
            loss = nn.functional.cross_entropy(m(*batch([T["fit"][i] for i in ids])), y[ids], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        acc = (predict(m, T["valid"]).argmax(1) == Y["valid"]).mean()
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])
    return m


def measure(p, y, off):
    """The lowest cut-off that meets both limits on validation data."""
    s, g = p.max(1), p.argmax(1)
    order = np.argsort(-s)
    good = np.cumsum((g == y)[order]) / np.arange(1, len(y) + 1)
    enough = np.flatnonzero(good >= TARGET)
    accurate = float(s[order][enough[-1]]) if len(enough) else 1.0
    return s, g, max(accurate, float(np.nextafter(np.quantile(off.max(1), 1 - OFF_LIMIT), 1)))


def interval(hit, seed=0):
    r = np.random.default_rng(seed)
    return [float(v) for v in np.percentile([hit[r.integers(len(hit), size=len(hit))].mean() for _ in range(2000)], [2.5, 97.5])]


def report(p):
    s, g, cut = measure(p["valid"], Y["valid"], p["off_valid"])
    out = {"valid_accuracy": float((g == Y["valid"]).mean()), "threshold": cut}
    s, g = p["test"].max(1), p["test"].argmax(1)
    hit, auto = g == Y["test"], s >= cut
    out |= {"test_accuracy": float(hit.mean()), "test_accuracy_ci": interval(hit), "team_accuracy": float((team[g] == team[Y["test"]]).mean()),
            "auto_share": float(auto.mean()), "auto_accuracy": float(hit[auto].mean()), "auto_accuracy_ci": interval(hit[auto]),
            "auto_team_accuracy": float((team[g] == team[Y["test"]])[auto].mean()), "off_topic_auto_share": float((p["off"].max(1) >= cut).mean())}
    return out


if __name__ == "__main__":
    start, runs = time.time(), {}
    runs["Logistic regression, words"] = logistic(TfidfVectorizer(analyzer=words, sublinear_tf=True))
    runs["Logistic regression, word pieces"] = logistic(TfidfVectorizer(analyzer=pieces, sublinear_tf=True, min_df=2))
    nets = [neural(s) for s in (1, 2, 3)]
    each = [{k: predict(m, T[k]) for k in SETS} for m in nets]
    for i, e in enumerate(each):
        runs[f"Neural network, start {i + 1}"] = e
    models = {k: report(v) for k, v in runs.items()}
    names = [k for k in models if k.startswith("Neural")]
    best = max(names, key=lambda k: models[k]["valid_accuracy"])     # all choices use validation only
    simple = "Logistic regression, word pieces"
    chosen = max([best, simple, "Logistic regression, words"], key=lambda k: models[k]["valid_accuracy"])
    for k, v in models.items():
        print(f"{k:36} valid {v['valid_accuracy']:.4f} test {v['test_accuracy']:.4f} team {v['team_accuracy']:.4f} auto {v['auto_share']:.3f} at {v['auto_accuracy']:.4f} off-topic {v['off_topic_auto_share']:.3f}")
    p = runs[chosen]["test"]
    wrong = {}
    for a, b in zip(Y["test"], p.argmax(1)):
        if a != b:
            wrong[(topics[a], topics[b])] = wrong.get((topics[a], topics[b]), 0) + 1
    gain = (runs[best]["test"].argmax(1) == Y["test"]).astype(float) - (runs[simple]["test"].argmax(1) == Y["test"])
    MODEL.mkdir(exist_ok=True)
    json.dump({"checks": checks, "models": models, "chosen": chosen, "gain_over_simple": float(gain.mean()), "gain_ci": interval(gain),
               "top_mistakes": [[*k, v] for k, v in sorted(wrong.items(), key=lambda x: -x[1])[:8]], "seconds": round(time.time() - start)},
              open(MODEL / "summary.json", "w"), indent=2)
    if chosen == best:
        m = nets[names.index(best)]
        arrays = [m.piece.weight, m.word.weight, m.hidden.weight, m.hidden.bias, m.out.weight, m.out.bias]
        with open(MODEL / "weights.bin", "wb") as f:
            for a in arrays:
                f.write(a.detach().numpy().astype(">f4").tobytes())
        json.dump({"topics": topics, "teams": [TEAM[t] for t in topics], "threshold": models[best]["threshold"],
                   "shapes": [list(a.shape) for a in arrays], "pieces": list(piece_id), "words": list(word_id)}, open(MODEL / "model.json", "w"))
        keep = {"test": T["test"], "off": T["off"]}
        json.dump([{"text": t, "topic": topics[int(q.argmax())], "confidence": float(q.max())}
                   for k in keep for t, q in zip(keep[k], runs[best][k])], open(MODEL / "python_answers.json", "w"))
    print("chosen:", chosen, "gain", gain.mean(), interval(gain), "seconds", round(time.time() - start))
