--!strict
-- Finds out how many workers this server really runs at the same moment. Roblox doesn't say, and
-- workers that wait for one another stand still when there are more of them than that.
local HttpService = game:GetService("HttpService")
local Registry = game:GetService("SharedTableRegistry")
local Cores = {}
local ROUNDS = 12

-- How many of ROUNDS frames had all `count` workers running together, and the longest wait in ms.
function Cores.try(count: number): (number, number)
	local name = "Cores" .. HttpService:GenerateGUID(false)
	local st: any = SharedTable.new({ ready = 0, done = 0, slowest = 0 })
	for r = 1, ROUNDS do st["met" .. r] = 0; st["ok" .. r] = 0 end
	Registry:SetSharedTable(name, st)
	local actors = {}
	for id = 1, count do
		local a = Instance.new("Actor")
		a.Name = "Core" .. id
		a:SetAttribute("Table", name); a:SetAttribute("Count", count); a:SetAttribute("Rounds", ROUNDS)
		local s = script.Parent.CoreTest:Clone()
		s.Enabled = true
		s.Parent = a
		a.Parent = game:GetService("ServerScriptService")
		actors[id] = a
	end
	local limit = os.clock() + 10
	while st.ready < count and os.clock() < limit do task.wait() end
	for _, a in actors do a:SendMessage("go") end
	while st.done < count and os.clock() < limit do task.wait() end
	local good = 0
	for r = 1, ROUNDS do if st["ok" .. r] == count then good += 1 end end
	local slowest = st.slowest / 1000
	for _, a in actors do a:Destroy() end
	return good, slowest
end

function Cores.count(most: number): number
	for n = most, 2, -1 do
		if Cores.try(n) >= ROUNDS - 1 then return n end
	end
	return 1
end
Cores.ROUNDS = ROUNDS
return Cores
