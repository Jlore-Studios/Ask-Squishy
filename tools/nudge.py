import re
s = open("tools/expect.py", encoding="utf8").read(); a = s.index("from tokenizers import"); exec(compile(s[:a], "expect", "exec"))
X = json.load(open("build/ref/expect.json")); L = torch.from_numpy(np.fromfile("build/ref/logits.bin", "<f4")).view(len(X["prompt"]), -1).cuda()
W["embed_tokens.weight"] = W["embed_tokens.weight"] * (1 + 1e-6 * torch.randn_like(W["embed_tokens.weight"])); net.start(1); d = []; same = 0
for i, t in enumerate(X["prompt"][:20]):
    l = net.step(torch.tensor([t]))[0]; d.append((l - L[i]).abs().mean().item()); same += int(l.argmax() == L[i].argmax())
say(f"nudged by a millionth: average difference {sum(d)/len(d):.4f}, same first choice {same} of 20")
