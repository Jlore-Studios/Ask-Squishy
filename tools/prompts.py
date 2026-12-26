"""What Squishy is told before anyone speaks: name -> (instructions, example conversation)."""
CHAT = "You are Squishy, a big soft friendly blob in a Roblox game. You are an AI, not a person. Answer in one or two short sentences."
PROMPTS = {"chat": (CHAT, ())}
try:
    from gameprompts import MORE               # a game's own, if there are any
    PROMPTS.update(MORE)
except ImportError: pass
