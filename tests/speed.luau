-- Old and new engine side by side without machine code (as on Roblox now), step by step in turns, so that a busy
-- PC slows both. Only a sixth of the rows: this times the work, the answers are checked by tests/engine.luau.
local H = require("./harness")
local PART, STEPS = 6, 4
local function make(kernel: any)
	local spent, count = {}, {}
	local timed = setmetatable({}, { __index = kernel })
	for _, name in { "mul", "round" } do
		timed[name] = function(...) local t = os.clock(); kernel[name](...); spent[name] = (spent[name] or 0) + os.clock() - t end
	end
	-- worker 1 of PART: everything it doesn't get from the others stays zero
	local e = H.Engine.new(H.Loader.source(H.man, H.file(), function() end), { id = 1, count = PART, swap = function() end }, timed)
	return { e = e, s = e:state(), spent = spent, all = 0 }
end
local list = { old = make(H.Kernel), new = make(H.Columns) }
for i = 1, STEPS + 1 do
	for _, name in { "old", "new" } do
		local x = list[name]
		if i == 2 then x.all = 0; table.clear(x.spent) end -- the first one warms up
		local t = os.clock(); x.e:step(x.s, 10 + i, true); x.all += os.clock() - t
	end
end
for _, name in { "old", "new" } do
	local x = list[name]
	local k = PART / STEPS
	print(string.format("%s: %.2f s of one core a word-piece: multiplying %.2f, rounding %.2f, the rest %.2f", name, x.all * k, x.spent.mul * k, x.spent.round * k, (x.all - x.spent.mul - x.spent.round) * k))
end
print(string.format("%.2f times as fast", list.old.all / list.new.all))
