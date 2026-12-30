# Ask-Squishy: Qwen3.5-0.8B in Luau

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) rewritten in Luau, so it runs inside a Roblox
server: no web calls and no outside computer. It is the brain of Squishy, a jelly blob in a Roblox game.
The game itself is not in this repository.

Work in progress. It answers correctly on a real Roblox server, but slowly: 2.0 to 2.5 seconds a
word-piece (2026-12-26), because Roblox has machine code (`--!native`) switched off at the moment. The new loop of
2026-12-27 takes 1.6 to 1.8 s on a live server, and is 2.3 times faster in Studio. It is ready about 22 seconds after
the server starts and used about 3.3 GB of memory with the old loop.

## How it works

Everything that runs in Roblox is in `src/server/Model`.

- `Tokenizer`: text to word-pieces and back.
- `Engine`: the 24 layers. 18 use gated linear attention (Gated DeltaNet), 6 use full attention.
- `Kernel`: the matrix multiplication. Weights are whole numbers from -31 to 31. Three rows are packed
  into one 64-bit number, so one multiplication does three, exactly. The faster one with machine code.
- `Columns`: the same for servers without machine code, written by `tools/columns.py`. See Speed.
- `Worker`: several Actors share the work and swap results through a SharedTable.
- `Cores`: measures how many workers the server really runs at once. A live server for 4 people ran 2;
  with more than that, they wait for each other.
- `Loader`, `Store`, `Fetch`: read the weights, from the place or from private model assets.
- `Brain`: what a game calls. It queues questions, remembers conversations and streams the answer.

```lua
local Brain = require(game.ServerScriptService.Model.Brain)
Brain.start({ weights = game.ServerStorage.Weights, workers = 4, slice = 0.045 }) -- 4 at most
Brain.pace(0.09) -- longer turns: a little faster, but fewer frames a second for the rest of the server
Brain.ask({ base = "chat", text = "Why is the sky blue?", max = 60, onDone = function(r) print(r.text) end })
```

If you show answers to players, filter them with `TextService` and follow Roblox's rules for AI chat.

## Speed, and why not 100 times

Measured on 2026-12-27, one word-piece, two workers:

| | Old loop (`Kernel`) | New loop (`Columns`) |
|---|---|---|
| Live Roblox server | 2.0 to 2.5 s | 1.58 to 1.78 s |
| Studio, same place, runs in turn (new, old, new) | 1.51 to 1.58 s | 0.64 to 0.71 s |
| Lune without machine code, one core | 14.85 s | 4.95 s |
| Lune with machine code, one core | 0.39 s | slower, not used |

The new loop was timed in Studio before its last change, which made it more exact and 3 to 12% slower (0.76 to
0.84 s in a later run, with other programs open). The live times are the averages of three questions on one
server, at 17 frames a second; the old ones come from other servers and days.

**Why a live server is slower than a PC, and what changed on 2026-12-28.** The loop of 2026-12-27 read 64 long
lists side by side. That is quick while the lists are small, but the model fills 1.4 GB, and a live server's memory
is slower than a PC's. The weights now lie in small tables in the order they are read. Measured on a live server
with test data, two runs each, before the change was published:

| Size of the data | 64 lists side by side | Small tables |
|---|---|---|
| 0.3 MB | 2.65 and 2.39 ns a weight | 2.15 and 2.28 |
| 8 MB | 3.31 and 3.55 | 2.63 and 2.50 |
| 64 MB | 3.55 and 3.40 | 2.78 and 2.56 |
| 256 MB | 3.68 and 3.56 | 2.65 and 2.70 |

So about a quarter less time multiplying. In Studio a word-piece takes 0.59 to 0.73 s with the small tables (0.75 to
0.91 s in a later run, with other programs open); the times in the first table are from before. With the whole model a live server took
1.13 to 1.31 s a word-piece on 2026-12-29 (before: 1.58 to 1.78 s).

**2026-12-29: tables of exactly 64 vectors, read with `table.unpack`.** Outside Roblox this loop is 1.25 times as fast. In
Studio, old and new taking turns 14 times (`tests/Race.server.luau`), it is 1.04 times as fast (0.99 to 1.14). On one live
server it took 0.76 to 0.90 s a word-piece (four answers, 2026-12-29). Servers differ, so not all of that is the loop. It needs 40% less memory: Roblox gives a table of up to 1,024 bytes what it needs, and anything larger 4,096.

**Fewer fixed marks (2026-12-29).** Behind every question the model expects 9 marks (`<|im_end|>`, a new line and so on), each as
slow as a word. 6 of them do: 81.2% of 69 questions right against 76.8% with all 9 (give or take 5 points), and 15% fewer
word-pieces for the same answer. This is fewer words, not a faster engine.

A server checks at the start which loop is faster there and takes that one, so `Kernel` returns by itself
when Roblox turns machine code back on.

**What the new loop does.** Without machine code every Luau instruction costs a few nanoseconds, whatever it
does. So each one has to do as much as it can: a `vector` holds six weights (three lanes, two whole numbers in
each, 32,768 apart), and three instructions (read, multiply, add) work on all six. Inputs that round to zero are
left out. The next word is chosen in two steps: a rough look at all 66,000 pieces, then the exact scores of the
best 64.

**What it costs.** A lane keeps 24 bits, so the results are off by about 0.12%. The original's next piece is then the
first choice 94.3% of the time instead of 95.6% (averages of three runs over 369 pieces, `tools/rounding.py`). A
change of one millionth already flips 3% of the choices, so part of that is noise.

**Why 100 times faster can't be done here:**

- Every word-piece needs 565 million multiplications, one for each weight. There is no way around them that
  keeps the answers the same: leaving out even 16% of the work changed 9% of the word choices.
- 100 times faster than 2.25 s is 0.0225 s. On two cores that is 0.08 ns a weight, a quarter of one
  tick of a 3 GHz processor, and about 20 GB of weights to read every second.
- One Luau instruction takes about 4 to 6 ns in Studio. At six weights for three instructions a word-piece is
  about 320 million of them with everything around it, so about 0.65 s on two cores. That is what is measured: the
  loop is at its limit. More weights in one number don't fit: a lane holds 24 bits exactly, and two sums of
  6-bit weights and inputs fill them.
- Roblox's built-in functions don't get there either (measured in Studio): matrix times vector 4.2 ns a weight,
  matrix times matrix 2.8, adding images 0.16. Even one image addition for each weight would be
  25 times at best, and it can't multiply.
- With machine code the old loop takes 0.68 ns a weight, about 0.2 s a word-piece on two cores: about 12 times
  faster than the old live speed. That is up to Roblox.
- More cores would help, but a live server for 4 people runs two workers at once.

## How close it is to the original

| | |
|---|---|
| Size | 465 MB instead of 1.7 GB |
| Weights | 6 bits, one scale per 32 columns |
| Same next word as the original | 94.0% |
| ... where the original was sure | 98.6% |
| Vocabulary | about 66,000 pieces, mostly English |

Before shrinking, the reference it was built from picked the same next word as the official library in
24 of 24 cases.

## Building it

The weights are not here. You need an NVIDIA graphics card, Python with PyTorch, `transformers`,
`tokenizers`, `safetensors` and `numpy`, plus [Rojo](https://rojo.space) and
[Lune](https://lune-org.github.io/docs).

1. Download `Qwen/Qwen3.5-0.8B` into `model/Qwen3.5-0.8B`, and make the folder `build/ref`.
2. `python tools/export.py` shrinks the model into `build/model`.
3. `python tools/states.py` adds its memory of the instructions in `tools/prompts.py`, so a server
   starts ready.
4. `lune run tools/pack.luau` packs the weights for a local place.
5. `rojo build tests/brain.project.json -o build/brain.rbxl`, open it in Studio and press Play. It asks
   three questions and prints the answers. Studio needs about 8 GB of memory for it.

`lune run tools/parts.luau` cuts the weights into files small enough to upload as model assets.

## Tests

```
python tools/reference.py
python tools/expect.py logits
lune run tests/tokenizer.luau
lune run tests/engine.luau 3 8
```

The engine test compares every score with the reference, with 3 workers over 8 word-pieces (add `columns` for the
new loop). `tests/kernel.luau` compares the two loops, `tests/agree.luau` their word choices on real answers,
`tests/speed.luau slow` times them without machine code, and `tools/skip.py`, `tools/shortcuts.py` and
`tools/rounding.py` measure what leaving work out and rounding do to the answers.

## Credits

Qwen3.5-0.8B is by the Qwen team at Alibaba Cloud, under the Apache License 2.0. The tools here change its
weights: fewer bits and a smaller vocabulary. Not affiliated with Qwen or Roblox.

## License

Copyright 2026 Jlore Studios. The code in this repository is under the [Apache License 2.0](LICENSE): you can use,
change and share it, for money too, if you keep the notices. The game around it is not in this repository and is not
covered. The model's weights are Qwen's, under their own copy of the same license.
