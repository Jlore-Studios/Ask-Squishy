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

local st: any, tok: any, man: any
local actors: { Actor } = {}
local out = Instance.new("BindableEvent")
local waiting: { any }, current: any = {}, nil
local events: { [string]: { any } } = {}
local nextId, conversations = 0, {} :: { [string]: { base: string, position: number } }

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

local function begin(count: number, weights: Folder, slice: number): (boolean, string?)
	for _, a in actors do a:Destroy() end
	actors, events = {}, {}
	st = SharedTable.new({ met = 0, pause = 0, written = 0, halt = 0, cancel = 0, dead = false, loaded = 0, waits = 0 })
	local name = "Brain" .. HttpService:GenerateGUID(false)
	Registry:SetSharedTable(name, st)
	for id = 1, count do
		local a = Instance.new("Actor")
		a.Name = "Worker" .. id
		a:SetAttribute("Id", id); a:SetAttribute("Count", count); a:SetAttribute("Table", name); a:SetAttribute("Slice", slice)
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
	return expect("loaded", count, 900)
end

local function send(job: any): any
	nextId += 1
	job.id = nextId
	job.stop, job.stop2 = man.special.im_end, man.special.end_of_text
	job.temperature, job.topP, job.presence = job.temperature or 0, job.topP or 0.9, job.presence or 0
	job.seed = job.seed or math.random(1, 1e9)
	events.done = nil
	local shown, ids = st.written, {}
	for _, a in actors do a:SendMessage("job", job) end
	while not events.done and not events.failed do
		while shown < st.written do
			shown += 1
			table.insert(ids, st["w" .. shown % 512])
			if job.onText then task.spawn(job.onText, tok:decode(ids)) end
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

-- The model file also holds its memory after reading each set of instructions.
function Brain.start(options: { weights: Folder, workers: number, slice: number })
	man = Store.index(options.weights)
	local words, at = Store.open(options.weights)(man.words.offset, man.words.bytes)
	assert(at == 0)
	tok = Tokenizer.new(words, man.special)
	local count = Cores.count(options.workers) -- `workers` is the most to use
	Brain.workers = count
	while true do
		local ok, e = begin(count, options.weights, options.slice)
		if ok then break end
		warn("[Brain] could not run with", count, "workers:", e)
		if count == 1 then Brain.status = "Asleep (it could not start)"; return false end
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
				if r.reason == "failed" then Brain.ready, Brain.status = false, "Asleep (it stopped)" end
			else
				task.wait()
			end
		end
		for _, job in waiting do task.spawn(job.onDone, { reason = "failed", text = "" }) end
		waiting = {}
	end)
	return true
end

export type Ask = { base: string, text: string, conversation: string?, max: number, temperature: number?, topP: number?, presence: number?, seed: number?, onText: ((string) -> ())?, onStart: (() -> ())?, onDone: (any) -> (), cancelled: (() -> boolean)? }
-- Puts a question in the queue; returns how many are ahead of it.
function Brain.ask(a: Ask): number
	local job = table.clone(a) :: any
	local c = a.conversation and conversations[a.conversation]
	job.fresh = not c or c.base ~= a.base or c.position > man.states[a.base].pos + 700
	job.tokens = tok:user(a.text, not job.fresh)
	table.insert(waiting, job)
	return #waiting - 1 + (if current then 1 else 0)
end
function Brain.busy(): boolean return current ~= nil end
function Brain.count(text: string): number return #tok:encode(text) end
function Brain.forget(name: string)
	conversations[name] = nil
	for _, a in actors do a:SendMessage("forget", name) end
end
return Brain
