--!native
--!strict
--!optimize 2
-- One of the parallel workers that run the model together. Cloned into an Actor by Brain.
local actor = script:GetActor()
if not actor then return end

local Registry = game:GetService("SharedTableRegistry")
local model = script:FindFirstChild("Model").Value
local Engine, Loader = require(model.Engine) :: any, require(model.Loader) :: any
local Store = require(model.Store) :: any
local Kernel, Columns = require(model.Kernel) :: any, require(model.Columns) :: any

local id: number, count: number = actor:GetAttribute("Id"), actor:GetAttribute("Count")
local st: any = Registry:GetSharedTable(actor:GetAttribute("Table"))
local out: BindableEvent = script.Out.Value
local slice: number = actor:GetAttribute("Slice")
local clock = os.clock

-- Swapping results. Everyone writes its part, counts itself in, and waits for the rest. Two sets
-- of slots take turns, so a fast worker never overwrites what a slow one is still reading.
local round, deadline, stopped = 0, 0, false
local mine, theirs = { "a" .. id, "b" .. id }, { {}, {} }
for w = 1, count do theirs[1][w] = "a" .. w; theirs[2][w] = "b" .. w end

local function meet()
	round += 1
	local want = round * count
	SharedTable.increment(st, "met", 1)
	if st.met < want then
		local t = clock()
		local give, step = t + 40, t + 0.25
		while st.met < want do
			if st.dead then error("another worker stopped") end
			local now = clock()
			if now > step then -- the others aren't running: end the frame, so that they get their turn
				if now > give then st.dead = true; error("the workers do not run at the same time") end
				SharedTable.increment(st, "waits", 1)
				task.wait()
				step = clock() + 0.25
			end
		end
	end
end
local function breathe() -- lets the rest of the server run for a frame
	task.synchronize()
	task.wait()
	task.desynchronize()
	meet()
	deadline = clock() + slice
end
local comm = { id = id, count = count }
function comm.swap(buf: buffer, r: { number })
	local set = (round + 1) % 2 + 1
	local from, to = r[id * 2 - 1], r[id * 2]
	if to > from then
		local part = buffer.create(to - from)
		buffer.copy(part, 0, buf, from, to - from)
		st[mine[set]] = part
	end
	if id == 1 and clock() > deadline then st.pause = round + 1 end
	meet()
	for w = 1, count do
		if w ~= id and r[w * 2] > r[w * 2 - 1] then buffer.copy(buf, r[w * 2 - 1], st[theirs[set][w]]) end
	end
	if st.pause == round then breathe() end
end

local engine: any
local speed = ""
local states: { [string]: any } = {}

local function load()
	local folder = script.Weights.Value
	local read = Store.open(folder, function(bytes) SharedTable.increment(st, "loaded", bytes) end)
	local man = Store.index(folder)
	local source = Loader.source(man, read, function() task.wait() end)
	local better, old, new = Columns.faster(source, Kernel) -- machine code can be on or off on a Roblox server
	if actor:GetAttribute("Engine") then better = actor:GetAttribute("Engine") == "columns" end -- for the tests
	speed = `{if better then "columns" else "machine code"} (ns a weight: machine code {string.format("%.2f", old)}, columns {string.format("%.2f", new)})`
	engine = Engine.new(source, comm, if better then Columns else Kernel)
	for name, saved in man.states do states[name] = engine:restore(read, saved, function() task.wait() end) end
end

-- Reads word-pieces into a memory. stop() is asked by worker 1 before each; everyone then stops at the same one.
-- Returns how many were read.
local function feed(state: any, tokens: { number }, choose: boolean, stop: (() -> boolean)?, show: boolean?): number
	for i, t in tokens do
		if show and id == 1 then st.at = #tokens - i end -- how many are left, for whoever watches
		if stop then
			if id == 1 and stop() then st.halt = -i end
			comm.swap(buffer.create(4), table.create(count * 2, 0)) -- so all workers stop at the same word
			if st.halt == -i then
				meet()
				if id == 1 then st.halt = 0 end -- only now has every worker seen it
				meet()
				return i - 1
			end
		end
		engine:step(state, t, choose and i == #tokens)
	end
	return #tokens
end
local function begin()
	task.desynchronize()
	meet()
	deadline = clock() + slice
end

-- job: { id, order, base?, conversation?, save?, tokens, after, max, temperature, topP, presence, seed, stop }
local function run(job: any)
	local state
	if job.conversation and states[job.conversation] and not job.fresh then
		state = engine:copy(states[job.conversation]) -- a copy, so a question stopped halfway leaves no trace
		state.todo = states[job.conversation].todo
	else
		state = if job.base then engine:copy(states[job.base]) else engine:state()
	end
	begin()
	stopped = false
	local t0 = clock()
	local tokens = table.clone(job.tokens)
	if state.todo then -- what the end of the last answer left to read
		tokens = table.move(tokens, 1, #tokens, #state.todo + 1, table.clone(state.todo))
		state.todo = nil
	end
	local through = feed(state, tokens, job.max > 0, function() return st.cancel == job.id end, true)
	if through < #tokens then
		task.synchronize()
		if id == 1 then out:Fire("done", { id = job.id, reason = "cancelled", read = through, made = 0, reading = clock() - t0, writing = 0 }) end
		return
	end
	local t1 = clock()
	local made, seen, rng = 0, {}, Random.new(job.seed or 1)
	local reason, pending = "length", nil :: number?
	while made < job.max do
		local best = engine:best(20, function(piece: number, score: number): number
			return if seen[piece] then score - job.presence else score
		end)
		local pick = best[1][1]
		if job.temperature > 0 then
			local total, sum, top = 0, 0, best[1][2]
			local p = table.create(#best, 0)
			for i, b in best do p[i] = math.exp((b[2] - top) / job.temperature); total += p[i] end
			local cut = 0
			for i = 1, #p do cut += p[i]; if cut >= total * job.topP then total = cut; for j = #p, i + 1, -1 do p[j] = nil end break end end
			local r = rng:NextNumber() * total
			for i, v in p do sum += v; if r <= sum then pick = best[i][1]; break end end
		end
		made += 1
		seen[pick] = true
		pending = pick
		if pick == job.stop or pick == job.stop2 then reason = "stop"; break end
		if id == 1 then
			local n = st.written + 1
			local sum, few = 0, {} -- what it was choosing between: the likeliest three, and how sure it was
			for _, b in best do sum += math.exp(b[2] - best[1][2]) end
			for i = 1, math.min(3, #best) do few[i] = `{best[i][1]}:{math.round(math.exp(best[i][2] - best[1][2]) / sum * 100)}` end
			st["p" .. n % 512] = table.concat(few, " ")
			st["w" .. n % 512] = pick
			st.written = n
			st.pause = round + 1 -- show it on the next frame
			if st.cancel == job.id then st.halt = made end
		end
		comm.swap(buffer.create(4), table.create(count * 2, 0))
		if st.halt == made then reason = "cancelled"; break end
		if made < job.max then engine:step(state, pick, true); pending = nil end
	end
	local t2 = clock()
	local todo = table.clone(job.after) -- the start of the next question, whatever it will be
	if pending ~= job.stop then table.insert(todo, 1, job.stop) end
	if pending then table.insert(todo, 1, pending) end
	state.todo = todo
	if job.conversation then states[job.conversation] = state end
	if job.save then states[job.save] = state end
	meet()
	if id == 1 then st.halt = 0 end
	task.synchronize()
	if id == 1 then
		out:Fire("done", { id = job.id, reason = reason, read = #tokens, made = made, reading = t1 - t0, writing = t2 - t1, position = state.pos + #todo })
	end
	if job.conversation then -- nobody else waits: read that start now, so the next answer comes sooner
		begin()
		local n = feed(state, todo, false, function() return st.asked ~= job.order end)
		state.todo = if n < #todo then table.move(todo, n + 1, #todo, 1, {}) else nil
		task.synchronize()
	end
end

local working = false
local function guard(what: string, f: (...any) -> (), ...: any)
	while working do task.wait() end -- a message can arrive while the last one still reads ahead
	working = true
	local ok, e = xpcall(f, function(m) return tostring(m) .. "\n" .. debug.traceback() end, ...)
	working = false
	if not ok then
		task.synchronize()
		st.dead = true
		out:Fire("failed", { what = what, message = e, worker = id })
	end
end
actor:BindToMessage("load", function() guard("load", function()
	load()
	out:Fire("loaded", { worker = id, memory = gcinfo(), speed = speed })
end) end)
actor:BindToMessage("warm", function(head: { number }) guard("warm", function()
	local names = {}
	for name in states do table.insert(names, name) end
	table.sort(names) -- everyone in the same order
	begin()
	for _, name in names do feed(states[name], head, false) end
	task.synchronize()
	out:Fire("warm", { worker = id })
end) end)
actor:BindToMessage("job", function(job) guard("job", run, job) end)
actor:BindToMessage("forget", function(name) states[name] = nil end)
out:Fire("ready", { worker = id })
