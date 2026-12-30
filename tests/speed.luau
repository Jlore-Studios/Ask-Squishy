-- Two engines side by side without machine code (as on Roblox now), step by step in turns, so that a busy PC slows
-- both: speed.luau slow [FOLDER]. Old is Kernel, or the Engine.luau and Columns.luau in FOLDER. Only a quarter of the
-- rows: this times the work, the answers are checked by tests/engine.luau. Both start behind the game maker's
-- instructions (419 word-pieces), so the attention has something to look at. Lune has no readvectorf32x3, the harness
-- makes one of four calls: that is slower than on Roblox and counts in "the rest".
local H = require("./harness")
local PART, STEPS = 4, 6
local folder = require("@lune/process").args[2]
local function make(Engine: any, kernel: any)
	local spent = {}
	local timed = setmetatable({}, { __index = kernel })
	for _, name in { "mul", "round", "best" } do
		timed[name] = kernel[name] and function(...) local t = os.clock(); local r = kernel[name](...); spent[name] = (spent[name] or 0) + os.clock() - t; return r end
	end
	-- worker 1 of PART: everything it doesn't get from the others stays zero
	local read = H.file()
	local e = Engine.new(H.Loader.source(H.man, read, function() end), { id = 1, count = PART, swap = function() end }, timed)
	return { e = e, s = e:restore(read, H.man.states.code, function() end), spent = spent, all = {} }
end
local list = {
	old = if folder then make(H.module(folder .. "/Engine.luau"), H.module(folder .. "/Columns.luau")) else make(H.Engine, H.Kernel),
	new = make(H.Engine, H.Columns),
}
for i = 1, STEPS + 1 do
	for _, name in if i % 2 == 0 then { "old", "new" } else { "new", "old" } do
		local x = list[name]
		if i == 2 then table.clear(x.all); table.clear(x.spent) end -- the first one warms up
		local t = os.clock(); x.e:step(x.s, 10 + i, true); table.insert(x.all, os.clock() - t)
	end
end
local ratio = {}
for i, t in list.old.all do ratio[i] = t / list.new.all[i] end
for _, name in { "old", "new" } do
	local x = list[name]
	local all, k = 0, PART / STEPS
	for _, t in x.all do all += t end
	local mul, round, best = x.spent.mul * k, x.spent.round * k, (x.spent.best or 0) * k
	print(string.format("%s: %.2f s of one core a word-piece: multiplying %.2f, rounding %.2f, choosing %.2f, the rest %.2f", name, all * k, mul, round, best, all * k - mul - round - best))
end
table.sort(ratio)
print(string.format("%.2f times as fast (single steps from %.2f to %.2f)", ratio[#ratio // 2 + 1], ratio[1], ratio[#ratio]))
