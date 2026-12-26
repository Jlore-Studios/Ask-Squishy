--!strict
-- One of the pretend workers of Cores: every frame it waits up to 60 ms for the others to turn up.
local actor = script:GetActor()
if not actor then return end
local st: any = game:GetService("SharedTableRegistry"):GetSharedTable(actor:GetAttribute("Table"))
local count, rounds = actor:GetAttribute("Count") :: number, actor:GetAttribute("Rounds") :: number
actor:BindToMessage("go", function()
	for r = 1, rounds do
		task.wait()
		task.desynchronize()
		local t = os.clock()
		SharedTable.increment(st, "met" .. r, 1)
		while st["met" .. r] < count and os.clock() - t < 0.06 do end
		if st["met" .. r] >= count and os.clock() - t < 0.06 then SharedTable.increment(st, "ok" .. r, 1) end
		local us = math.floor((os.clock() - t) * 1e6)
		if us > st.slowest then st.slowest = us end
		task.synchronize()
	end
	SharedTable.increment(st, "done", 1)
end)
SharedTable.increment(st, "ready", 1)
