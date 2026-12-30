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
-- reading while somebody types: the same answer, and hardly anything left to read
local function typed(list: { any }) for _, x in list do local d = false; Brain.peek({ conversation = "stop", base = "chat", text = x[1], whole = x[2], onDone = function() d = true end }); while not d do task.wait() end end end
local function check(name: string, ok: boolean, more: string?) print("BRAIN", if ok then "ok  " else "WRONG", name, more or "") end
Brain.forget("stop"); one("My cat is called Biscuit.")
typed({ { "What is" }, { "What is my ca" }, { "What is my cat called?", true } })
Brain.peek({ conversation = "stop", base = "chat", text = "What is my cat called?", whole = true })
local quick = one("What is my cat called?")
check("typed ahead: same answer", quick.text == straight, quick.text); check("typed ahead: one left to read", quick.read == 1, `{quick.read} read, {quick.ahead} before, {string.format("%.1f", quick.took)} s`)
Brain.forget("stop"); one("My cat is called Biscuit.")
typed({ { "What is my dog", true }, { "What is the" }, { "What is my dog called?", true } })
local other = one("What is my cat called?")
check("changed its mind: same answer", other.text == straight, `{other.text} ({other.read} read, {other.ahead} before)`)
Brain.forget("stop"); one("My cat is called Biscuit.")
Brain.peek({ conversation = "stop", base = "chat", text = "What is my cat called? And please say it as a very long poem", whole = true }); task.wait(0.3)
local cut = one("What is my cat called?")
check("asked while it still read: same answer", cut.text == straight, `{cut.text} ({cut.read} read, {cut.ahead} before)`)
-- thinking with little room
Brain.forget("stop")
local thoughts, r = 0, nil :: any
Brain.ask({ base = "chat", text = "I had 50 Robux, bought a hat for 15 and a shirt for 20. How much is left?", conversation = "stop", max = 60, room = 40, temperature = 0, onThink = function(n) thoughts = n end, onText = function(t) if t:find("think>") then warn("BRAIN WRONG thoughts in the answer") end end, onDone = function(x) r = x end })
while not r do task.wait() end
check("thought and answered", thoughts > 0 and thoughts <= 40 and #r.text > 0 and not r.text:find("think"), `{thoughts} thoughts, then: {r.text} [{r.reason}, {r.made} made]`)
check("and goes on after it", #one("Thank you!").text > 0)
r = nil
Brain.ask({ base = "chat", text = "How are you?", conversation = "stop", max = 60, room = 40, temperature = 0, cancelled = function() return thoughts < 0 end, onThink = function(n) if n == 5 then thoughts = -1 end end, onDone = function(x) r = x end })
while not r do task.wait() end
check("stopped while thinking", r.reason == "cancelled" and r.text == "", r.reason .. " " .. r.text); check("and answers again", #one("What is 2 plus 2?").text > 0)
print("BRAIN all done")
