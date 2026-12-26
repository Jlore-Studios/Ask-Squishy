import torch, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "model", "Qwen3.5-0.8B")
SYSTEM = "You are Squishy, a big soft friendly blob in a Roblox game. Answer in one or two short sentences."
QUESTIONS = [
    "What is your name?", "Why is the sky blue?", "What is 7 times 8?", "Tell me a joke about cheese.",
    "What is the capital of Japan?", "How do plants eat?", "Which is heavier, a whale or a car?",
    "Give me a name for my pet dragon.", "Who wrote Romeo and Juliet?", "How many legs does a spider have?",
    "What should I build in Roblox?", "I am sad today.",
]
CODE = [
    "Write a short Roblox Luau script that makes a red part and changes its color every second.",
    "Write a short Roblox Luau script that makes a staircase of 10 parts using a for loop.",
]
def prompt(q, system=SYSTEM):
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def load():
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model
