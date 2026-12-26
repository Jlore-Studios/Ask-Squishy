local Brain = require(game:GetService("ServerScriptService").Model.Brain) :: any
local t = os.clock()
local ok = Brain.start({ weights = game:GetService("ServerStorage"):WaitForChild("Weights"), workers = workspace:GetAttribute("Workers") or 3, slice = 0.03 })
print("BRAIN started", ok, string.format("in %.1f s", os.clock() - t))
if not ok then return end
for _, q in { "What is your name?", "Why is the sky blue?", "Who wrote Romeo and Juliet?" } do
	local first
	local a = os.clock(); local done = false
	Brain.ask({ base = "chat", text = q, conversation = "test", max = 40, temperature = 0, onText = function() first = first or os.clock() - a end, onDone = function(r)
		print(string.format("BRAIN %s -> %s [%s] first word %.1f s, all %.1f s, reading %.3f s and writing %.3f s a piece", q, r.text, r.reason, first or -1, os.clock() - a, r.reading / r.read, r.writing / math.max(1, r.made))); done = true
	end })
	while not done do task.wait() end
end
print("BRAIN finished; server memory", math.floor(game:GetService("Stats"):GetTotalMemoryUsageMb()), "MB")
