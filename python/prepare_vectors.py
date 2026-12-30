"""Optional step: keeps only the word vectors the training text needs, from spaCy's en_core_web_md 3.8.0 (MIT)."""
import io, sys, zipfile
import numpy as np
import srsly
from spacy.strings import hash_string
from text import DATA, load_banking, words

z = zipfile.ZipFile(sys.argv[1])
root = next(n for n in z.namelist() if n.endswith("vocab/vectors"))
table, rows = np.load(io.BytesIO(z.read(root))), srsly.msgpack_loads(z.read(root.replace("vectors", "key2row")))
vocab = sorted({w for t in load_banking()[0]["text"] for w in words(t)})
known = [w for w in vocab if hash_string(w) in rows]
np.savez_compressed(DATA / "word_vectors.npz", words=np.array(known), vectors=table[[rows[hash_string(w)] for w in known]].astype(np.float16))
print(f"{len(known)} of {len(vocab)} training words have a vector")
