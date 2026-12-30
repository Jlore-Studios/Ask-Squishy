-- Old engine against new one on the same Roblox server, taking turns, so that whatever else the computer does slows
-- both. Each does a quarter of the rows (worker 1 of 4, nothing is swapped). Old: ModelOld (Engine and Columns).
local ServerScriptService = game:GetService("ServerScriptService")
local Model = ServerScriptService:WaitForChild("Model")
local Old = ServerScriptService:WaitForChild("ModelOld")
local Store, Loader = require(Model.Store) :: any, require(Model.Loader) :: any
local weights = game:GetService("ServerStorage"):WaitForChild("Weights")
local STEPS = workspace:GetAttribute("Steps") or 14
task.wait(4)
local stats = game:GetService("Stats")
local man = Store.index(weights)
local list = {}
for _, x in { { "old", Old }, { "new", Model } } do
	local before, t = stats:GetTotalMemoryUsageMb(), os.clock()
	local read = Store.open(weights, function() end)
	local e = (require(x[2].Engine) :: any).new(Loader.source(man, read, function() task.wait() end), { id = 1, count = 4, swap = function() end }, require(x[2].Columns))
	list[x[1]] = { e = e, s = e:restore(read, man.states.code, function() end), all = {} }
	task.wait(1)
	print(string.format("RACE %s loaded in %.1f s, %+.0f MB", x[1], os.clock() - t, stats:GetTotalMemoryUsageMb() - before))
end
for i = 0, STEPS do
	for _, name in if i % 2 == 0 then { "old", "new" } else { "new", "old" } do
		local x = list[name]
		task.wait()
		local t = os.clock(); x.e:step(x.s, 10 + i, true); local took = os.clock() - t
		if i > 0 then table.insert(x.all, took) end -- the first one warms up
	end
end
local ratio = {}
for i, t in list.old.all do ratio[i] = t / list.new.all[i] end
local function middle(l) l = table.clone(l); table.sort(l); return l[(#l + 1) // 2] end
print(string.format("RACE done: old %.3f s, new %.3f s for a quarter of a word-piece; old/new middle %.3f, from %.2f to %.2f", middle(list.old.all), middle(list.new.all), middle(ratio), math.min(table.unpack(ratio)), math.max(table.unpack(ratio))))
