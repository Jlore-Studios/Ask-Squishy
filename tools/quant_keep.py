import json, os
from common import *
def keep_ids(n=65536):
    from tokenizers import Tokenizer
    d = json.load(open(os.path.join(MODEL, "tokenizer.json"), encoding="utf8")); v = d["model"]["vocab"]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; k = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + k); k += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}; raw = {i: bytes(dec[c] for c in t) for t, i in v.items()}; rank = {t: i for i, t in raw.items()}
    keep = {i for i in raw if len(raw[i]) == 1} | set([i for i in sorted(raw) if len(raw[i]) > 1 and all(b < 128 for b in raw[i])][:n])
    tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json")); words = open(os.path.join(ROOT, "tools", "words.txt")).read().split()
    def pieces(b, limit):                      # the smaller pieces a word-piece is merged from
        parts = [b[i:i + 1] for i in range(len(b))]; seen = []
        while len(parts) > 1:
            r, i = min((rank.get(parts[i] + parts[i + 1], 1 << 30), i) for i in range(len(parts) - 1))
            if r >= limit: break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]; seen.append(r)
        return seen
    keep |= {i for i in raw if len(raw[i]) <= 6 and all(33 <= b < 127 and not chr(b).isalnum() for b in raw[i])}   # code punctuation, such as !")
    try:                                       # a game's own words, if there are any
        from gamewords import extra
        more, names = extra(tok); keep |= more; words += names
    except ImportError: pass
    for w in words:
        for s in (w, " " + w, "." + w, "\t" + w, "\n" + w, w + "(", "(" + w):
            for i in tok.encode(s).ids: keep.add(i)
    for i in list(keep): keep.update(pieces(raw[i], i))
    return sorted(keep), raw
SPECIAL = {"end_of_text": 248044, "im_start": 248045, "im_end": 248046, "think": 248068, "think_end": 248069}
