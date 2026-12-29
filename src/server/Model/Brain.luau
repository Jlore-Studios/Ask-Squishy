--!strict
-- The one place the game talks to the model. Starts the workers, reads the two system prompts
-- once, and runs one question at a time from a queue.
local HttpService = game:GetService("HttpService")
local Registry = game:GetService("SharedTableRegistry")
local ServerScriptService = game:GetService("ServerScriptService")
local Tokenizer = require(script.Parent.Tokenizer)
local Store = require(script.Parent.Store)
local Cores = require(script.Parent.Cores)

local Brain = {}
Brain.ready = false
Brain.status = "Waking up"
Brain.progress = 0
Brain.engine = ""

local st: any, tok: any, man: any
local actors: { Actor } = {}
local out = Instance.new("BindableEvent")
local waiting: { any }, current: any = {}, nil
local events: { [string]: { any } } = {}
local nextId, asked, conversations = 0, 0, {} :: { [string]: { base: string, position: number } }

out.Event:Connect(function(kind: string, info: any)
	events[kind] = events[kind] or {}
	table.insert(events[kind], info)
	if kind == "failed" then warn("[Brain]", info.what, "worker", info.worker, info.message) end
end)
local function expect(kind: string, n: number, limit: number): (boolean, string?)
	local t = os.clock()
	while #(events[kind] or {}) < n do
		if events.failed then return false, events.failed[1].message end
		if os.clock() - t > limit then return false, "timed out waiting for " .. kind end
		task.wait()
	end
	return true
end

local function begin(count: number, weights: Folder, slice: number, engine: string?): (boolean, string?)
	for _, a in actors do a:Destroy() end
	actors, events = {}, {}
	st = SharedTable.new({ met = 0, pause = 0, written = 0, halt = 0, cancel = 0, dead = false, loaded = 0, waits = 0, slice = slice, asked = asked, at = -1 })
	local name = "Brain" .. HttpService:GenerateGUID(false)
	Registry:SetSharedTable(name, st)
	for id = 1, count do
		local a = Instance.new("Actor")
		a.Name = "Worker" .. id
		a:SetAttribute("Id", id); a:SetAttribute("Count", count); a:SetAttribute("Table", name); a:SetAttribute("Engine", engine)
		local s = script.Parent.Worker:Clone()
		local m, o = Instance.new("ObjectValue"), Instance.new("ObjectValue")
		m.Name, m.Value, m.Parent = "Model", script.Parent, s
		o.Name, o.Value, o.Parent = "Out", out, s
		local w = Instance.new("ObjectValue")
		w.Name, w.Value, w.Parent = "Weights", weights, s
		s.Enabled = true
		s.Parent = a
		a.Parent = ServerScriptService
		actors[id] = a
	end
	local ok, e = expect("ready", count, 20)
	if not ok then return false, e end
	Brain.status = "Loading"
	for _, a in actors do a:SendMessage("load") end
	task.spawn(function() local s = st; while not events.failed and #(events.loaded or {}) < count do Brain.progress = math.min(1, s.loaded / man.all); task.wait(0.2) end end)
	ok, e = expect("loaded", count, 900)
	if not ok then return false, e end
	Brain.engine = events.loaded[1].speed
	for _, a in actors do a:SendMessage("warm", tok:head()) end
	return expect("warm", count, 120)
end

local function send(job: any): any
	local c = job.conversation and conversations[job.conversation]
	job.fresh = not c or c.base ~= job.base or c.position > man.states[job.base].pos + 700
	job.tokens = tok:user(job.text)
	if job.begin then tok:encode(job.begin, job.tokens) end -- the answer's first words; r.text goes on from there
	job.after = tok:head()
	table.move(job.after, 1, #job.after, 2)
	job.after[1] = tok:encode("\n")[1]
	nextId += 1
	job.id = nextId
	job.stop, job.stop2 = man.special.im_end, man.special.end_of_text
	job.temperature, job.topP, job.presence = job.temperature or 0, job.topP or 0.9, job.presence or 0
	job.seed = job.seed or math.random(1, 1e9)
	events.done = nil
	local shown, ids, at = st.written, {}, -1
	st.at = -1
	for _, a in actors do a:SendMessage("job", job) end
	while not events.done and not events.failed do
		if st.at ~= at then -- which word-piece it reads right now
			at = st.at
			if at >= 0 and job.onRead then task.spawn(job.onRead, #job.tokens - at, #job.tokens, tok:decode({ job.tokens[math.max(1, #job.tokens - at)] })) end
		end
		while shown < st.written do
			shown += 1
			table.insert(ids, st["w" .. shown % 512])
			local picks = {}
			for piece, sure in (st["p" .. shown % 512] or ""):gmatch("(%d+):(%d+)") do table.insert(picks, { tok:decode({ tonumber(piece) }), tonumber(sure), tonumber(piece) == ids[#ids] }) end
			if job.onText then task.spawn(job.onText, tok:decode(ids), picks) end
		end
		if job.cancelled and job.cancelled() then st.cancel = job.id end
		task.wait()
	end
	if events.failed then return { reason = "failed", text = "" } end
	local r = events.done[1]
	while shown < st.written do shown += 1; table.insert(ids, st["w" .. shown % 512]) end
	r.text, r.waits = tok:decode(ids), st.waits
	return r
end

-- Questions nobody waits for any more leave the queue at once, also while it still loads.
task.spawn(function()
	while true do
		for i = #waiting, 1, -1 do
			local job = waiting[i]
			if job.cancelled and job.cancelled() then table.remove(waiting, i); task.spawn(job.onDone, { reason = "cancelled", text = "" }) end
		end
		task.wait(0.2)
	end
end)
-- It can't answer any more: everyone still waiting is told.
function Brain.sleep(status: string)
	Brain.ready, Brain.status = false, status
	local left = waiting
	waiting = {}
	for _, job in left do task.spawn(job.onDone, { reason = "failed", text = "" }) end
end

-- How long the workers think before the rest of the server gets a turn. Longer is faster, but the server
-- runs fewer frames a second: good while nobody needs them. Counts from the next frame on.
local pace = nil :: number?
function Brain.pace(seconds: number) pace = seconds; if st and st.slice ~= seconds then st.slice = seconds end end

-- The model file also holds its memory after reading each set of instructions.
function Brain.start(options: { weights: Folder, workers: number, slice: number, engine: string? })
	man = Store.index(options.weights)
	local words, at = Store.open(options.weights)(man.words.offset, man.words.bytes)
	assert(at == 0)
	tok = Tokenizer.new(words, man.special)
	local count = Cores.count(options.workers) -- `workers` is the most to use
	Brain.workers = count
	while true do
		local ok, e = begin(count, options.weights, pace or options.slice, options.engine)
		if ok then break end
		warn("[Brain] could not run with", count, "workers:", e)
		if count == 1 then Brain.sleep("Asleep (it could not start)"); return false end
		count -= 1
	end
	Brain.ready, Brain.status, Brain.workers = true, "Awake", count
	task.spawn(function()
		while Brain.ready do
			local job = table.remove(waiting, 1)
			if job then
				current = job
				if job.onStart then task.spawn(job.onStart) end
				local r = if job.cancelled and job.cancelled() then { reason = "cancelled", text = "" } else send(job)
				current = nil
				if job.conversation and r.position then conversations[job.conversation] = { base = job.base, position = r.position } end
				task.spawn(job.onDone, r)
				if r.reason == "failed" then Brain.sleep("Asleep (it stopped)") end
			else
				task.wait()
			end
		end
	end)
	return true
end

export type Ask = { base: string, text: string, conversation: string?, max: number, temperature: number?, topP: number?, presence: number?, seed: number?, onText: ((string, { any }) -> ())?, onRead: ((number, number, string) -> ())?, onStart: (() -> ())?, onDone: (any) -> (), cancelled: (() -> boolean)? }
-- Puts a question in the queue, also before the model is awake; returns how many are ahead of it.
function Brain.ask(a: Ask): number
	local job = table.clone(a) :: any
	table.insert(waiting, job)
	asked += 1
	job.order = asked
	if st then st.asked = asked end
	return #waiting - 1 + (if current then 1 else 0)
end
function Brain.waiting(): number return #waiting end
function Brain.busy(): boolean return current ~= nil end
function Brain.count(text: string): number return #tok:encode(text) end
function Brain.forget(name: string)
	conversations[name] = nil
	for _, a in actors do a:SendMessage("forget", name) end
end
return Brain
