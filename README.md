# Ask-Squishy: Qwen3.5-0.8B in Luau

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) rewritten in Luau, so it runs inside a Roblox
server: no web calls and no outside computer. It is the brain of Squishy, a jelly blob in a Roblox game.
The game itself is not in this repository.

Work in progress. It answers correctly on a real Roblox server, but slowly: about 2.2 to 2.5 seconds a
word-piece (2026-12-26), because Roblox has machine code (`--!native`) switched off at the moment. It is
ready 22 seconds after the server starts and uses about 3.3 GB of memory.

## How it works

Everything that runs in Roblox is in `src/server/Model`.

- `Tokenizer`: text to word-pieces and back.
- `Engine`: the 24 layers. 18 use gated linear attention (Gated DeltaNet), 6 use full attention.
- `Kernel`: the matrix multiplication. Weights are whole numbers from -31 to 31. Three rows are packed
  into one 64-bit number, so one multiplication does three, exactly.
- `Worker`: several Actors share the work and swap results through a SharedTable.
- `Cores`: measures how many workers the server really runs at once. A live server for 4 people ran 2;
  with more than that, they wait for each other.
- `Loader`, `Store`, `Fetch`: read the weights, from the place or from private model assets.
- `Brain`: what a game calls. It queues questions, remembers conversations and streams the answer.

```lua
local Brain = require(game.ServerScriptService.Model.Brain)
Brain.start({ weights = game.ServerStorage.Weights, workers = 4, slice = 0.012 }) -- 4 at most
Brain.ask({ base = "chat", text = "Why is the sky blue?", max = 60, onDone = function(r) print(r.text) end })
```

If you show answers to players, filter them with `TextService` and follow Roblox's rules for AI chat.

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

The engine test compares every score with the reference, with 3 workers over 8 word-pieces.

## Credits

Qwen3.5-0.8B is by the Qwen team at Alibaba Cloud, under the Apache License 2.0. The tools here change its
weights: fewer bits and a smaller vocabulary. Not affiliated with Qwen or Roblox.

## License

Copyright 2026 Jlore Studios. The code in this repository is under the [Apache License 2.0](LICENSE): you can use,
change and share it, for money too, if you keep the notices. The game around it is not in this repository and is not
covered. The model's weights are Qwen's, under their own copy of the same license.
