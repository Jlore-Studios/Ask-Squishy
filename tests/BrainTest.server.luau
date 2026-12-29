local Brain = require(game:GetService("ServerScriptService").Model.Brain) :: any
local t = os.clock()
local ok = Brain.start({ weights = game:GetService("ServerStorage"):WaitForChild("Weights"), workers = workspace:GetAttribute("Workers") or 2, slice = workspace:GetAttribute("Slice") or 0.045, engine = workspace:GetAttribute("Engine") })
print("BRAIN started", ok, string.format("in %.1f s", os.clock() - t), Brain.engine)
local frames = 0
game:GetService("RunService").Heartbeat:Connect(function() frames += 1 end)
if not ok then return end
if workspace:GetAttribute("Paces") then -- short and long turns, one after the other, so that a busy computer hits both
	local sum, n = { [0.045] = 0, [0.09] = 0 }, { [0.045] = 0, [0.09] = 0 }
	for i = 1, 8 do
		local pace, done = if i % 2 == 1 then 0.045 else 0.09, false
		Brain.pace(pace); Brain.forget("pace")
		local a, f = os.clock(), frames
		Brain.ask({ base = "chat", text = "Who wrote Romeo and Juliet?", conversation = "pace", max = 12, temperature = 0, onDone = function(r)
			sum[pace] += r.reading + r.writing; n[pace] += r.read + r.made
			print(string.format("PACE %.3f: %.3f s a piece, %.0f frames a second", pace, (r.reading + r.writing) / (r.read + r.made), (frames - f) / (os.clock() - a))); done = true
		end })
		while not done do task.wait() end
	end
	print(string.format("PACE all: short %.3f s, long %.3f s a piece", sum[0.045] / n[0.045], sum[0.09] / n[0.09]))
	return
end
for _, q in { "What is your name?", "Why is the sky blue?", "Who wrote Romeo and Juliet?" } do
	local first
	local a, f = os.clock(), frames; local done = false
	Brain.ask({ base = "chat", text = q, conversation = "test", max = 40, temperature = 0, onText = function() first = first or os.clock() - a end, onDone = function(r)
		print(string.format("BRAIN %s -> %s [%s] first word %.1f s, all %.1f s, reading %.3f s and writing %.3f s a piece, %.0f frames a second", q, r.text, r.reason, first or -1, os.clock() - a, r.reading / r.read, r.writing / math.max(1, r.made), (frames - f) / (os.clock() - a))); done = true
	end })
	while not done do task.wait() end
end
print("BRAIN finished; server memory", math.floor(game:GetService("Stats"):GetTotalMemoryUsageMb()), "MB")
-- a question stopped while it is read must end soon and leave the chat's memory as it was
local function one(text: string, stopAfter: number?): any
	local r, a = nil, os.clock()
	Brain.ask({ base = "chat", text = text, conversation = "stop", max = 30, temperature = 0, cancelled = function() return stopAfter ~= nil and os.clock() - a > stopAfter end, onDone = function(x) r = x end })
	while not r do task.wait() end
	r.took = os.clock() - a
	return r
end
one("My cat is called Biscuit.")
local straight = one("What is my cat called?").text
Brain.forget("stop")
one("My cat is called Biscuit.")
local halted = one("Please tell me a very long story about a dragon, a castle, a river and a brave little mouse.", 0.5)
local after = one("What is my cat called?").text
print("BRAIN stopped:", halted.reason, halted.text == "", string.format("%.1f s", halted.took), "| same answer after a stop:", straight == after, "|", straight, "|", after)
