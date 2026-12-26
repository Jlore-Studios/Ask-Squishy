import torch, json, time, sys
from common import *; from step import *
from transformers import AutoTokenizer
torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained(MODEL); t0 = time.time()
net = Net(load_weights()); print("loaded", round(time.time() - t0, 1), "s; stop ids", tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]), flush=True)
chk = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True)
print("chat format matches:", chk == prompt("Hi"), flush=True)
qs = QUESTIONS + CODE; sysc = "You write short, correct Roblox Luau code. Reply with code only."
prompts = [tok(prompt(q, SYSTEM if q in QUESTIONS else sysc)).input_ids for q in qs]
with torch.no_grad(): seqs = generate(net, prompts, [40] * len(QUESTIONS) + [90] * len(CODE))
print("generated in", round(time.time() - t0, 1), "s", flush=True)
json.dump([{"q": q, "prompt": p, "ids": s, "answer": tok.decode(s[len(p):], skip_special_tokens=True)} for q, p, s in zip(qs, prompts, seqs)], open("build/ref/reference.json", "w"))
for q, p, s in zip(qs, prompts, seqs): print(f"{q}\n    -> {tok.decode(s[len(p):], skip_special_tokens=True)}")
