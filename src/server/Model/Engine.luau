--!native
--!strict
--!optimize 2
-- Qwen3.5 (text part) one word-piece at a time, split over several workers. Every worker runs
-- the same steps on its own rows and heads and swaps results through `comm.swap`, so all of
-- them hold the same numbers and choose the same next word-piece.
local Kernel = require(script.Parent.Kernel)

local Engine = {}
Engine.__index = Engine

local exp, sqrt, floor, cos, sin, log = math.exp, math.sqrt, math.floor, math.cos, math.sin, math.log
local ZERO = vector.zero

export type Comm = { id: number, count: number, swap: (buf: buffer, ranges: { number }) -> () }
-- comm.swap(buf, r): r holds byte offsets, two for each worker (from, to). Worker i has filled its part; afterwards all parts are filled.

local LAYERS, DIM, FFN = 24, 1024, 3584

local function share(n: number, id: number, count: number): (number, number)
	return n * (id - 1) // count, n * id // count
end

function Engine.new(source: any, comm: Comm)
	local self = setmetatable({}, Engine) :: any
	self.comm = comm
	self.vocab = source.vocab
	local id, count = comm.id, comm.count
	local function matrix(name: string)
		local t = source.tensors[name]
		local lo, hi = share(t.blocks, id, count)
		local groups = t.cols // 32
		local n = (hi - lo) * t.cols * 4
		local w, s = buffer.create(n * 8), buffer.create((hi - lo) * groups * 48)
		source.fill(t, lo, hi, w, s, Kernel.expand)
		return { rows = t.rows, cols = t.cols, blocks = t.blocks, lo = lo, hi = hi, w = w, s = s }
	end
	self.layers = table.create(LAYERS)
	for i = 0, LAYERS - 1 do
		local p, l = `layers.{i}.`, {} :: any
		l.norm1, l.norm2 = source.floats(p .. "input_layernorm.weight"), source.floats(p .. "post_attention_layernorm.weight")
		l.gate, l.up, l.down = matrix(p .. "mlp.gate_proj.weight"), matrix(p .. "mlp.up_proj.weight"), matrix(p .. "mlp.down_proj.weight")
		if i % 4 ~= 3 then
			p ..= "linear_attn."
			l.linear = true
			l.qkv, l.z, l.out = matrix(p .. "in_proj_qkv.weight"), matrix(p .. "in_proj_z.weight"), matrix(p .. "out_proj.weight")
			l.a, l.b = source.floats(p .. "in_proj_a.weight"), source.floats(p .. "in_proj_b.weight")
			l.conv, l.norm = source.floats(p .. "conv1d.weight"), source.floats(p .. "norm.weight")
			l.alog, l.dt = source.floats(p .. "A_log"), source.floats(p .. "dt_bias")
		else
			p ..= "self_attn."
			l.q, l.k, l.v, l.out = matrix(p .. "q_proj.weight"), matrix(p .. "k_proj.weight"), matrix(p .. "v_proj.weight"), matrix(p .. "o_proj.weight")
			l.qn, l.kn = source.floats(p .. "q_norm.weight"), source.floats(p .. "k_norm.weight")
		end
		self.layers[i + 1] = l
	end
	self.norm = source.floats("norm.weight")
	self.words = matrix("embed_tokens.weight")

	-- scratch space, reused for every step
	self.x, self.h = buffer.create(DIM * 4), buffer.create(DIM * 4)
	self.xi, self.xs = buffer.create(FFN * 8), table.create(FFN // 32, 0)
	self.mix = buffer.create((6144 + 2052) * 4) -- q, k, v, then z (its last block is padded)
	self.full = buffer.create((4104 + 516 + 516) * 4) -- q and gate, k, v, each padded to whole blocks
	self.o = buffer.create(2048 * 4)
	self.y = buffer.create(1032 * 4)
	self.g, self.u = buffer.create(3588 * 4), buffer.create(3588 * 4)
	self.logits = buffer.create(self.words.blocks * 48)
	self.kt, self.qt, self.A, self.B = table.create(128, 0), table.create(128, 0), table.create(43, ZERO), table.create(43, ZERO)
	self.inv = table.create(32, 0)
	for i = 0, 31 do self.inv[i + 1] = 1e7 ^ (-i / 32) end

	-- who fills which bytes in each swap
	local function rows(m: any, at: number)
		local r = {}
		for w = 1, count do
			local lo, hi = share(m.blocks, w, count)
			table.insert(r, at + lo * 48); table.insert(r, at + hi * 48)
		end
		return r
	end
	local function heads(n: number, bytes: number)
		local r = {}
		for w = 1, count do
			local lo, hi = share(n, w, count)
			table.insert(r, lo * bytes); table.insert(r, hi * bytes)
		end
		return r
	end
	local l, f = self.layers[1], self.layers[4]
	self.rQkv, self.rZ, self.rY = rows(l.qkv, 0), rows(l.z, 6144 * 4), rows(l.out, 0)
	self.rO, self.rO2 = heads(16, 512), heads(8, 1024)
	self.rQ, self.rK, self.rV = rows(f.q, 0), rows(f.k, 4104 * 4), rows(f.v, (4104 + 516) * 4)
	self.rG = rows(l.gate, 0)
	return self
end

-- A conversation's memory. Copy it to branch from a shared beginning.
function Engine.state(self: any): any
	local s = { pos = 0, conv = {}, mem = {}, keys = {}, values = {} } :: any
	local hLo, hHi = share(16, self.comm.id, self.comm.count)
	local fLo, fHi = share(8, self.comm.id, self.comm.count)
	for i = 1, LAYERS do
		local l = self.layers[i]
		if l.linear then
			s.conv[i] = buffer.create((l.qkv.hi - l.qkv.lo) * 12 * 12)
			local heads = {}
			for h = hLo, hHi - 1 do
				heads[h - hLo + 1] = { S = buffer.create(43 * 128 * 12), c = 1, k = table.create(128, 0), d = table.create(43, ZERO) }
			end
			s.mem[i] = heads
		else
			s.keys[i], s.values[i] = {}, {}
			for kv = 0, 1 do
				if fLo < (kv + 1) * 4 and fHi > kv * 4 then
					s.keys[i][kv + 1], s.values[i][kv + 1] = buffer.create(64 * 1056), buffer.create(64 * 1056)
				end
			end
		end
	end
	return s
end

local function clone(b: buffer): buffer
	local n = buffer.create(buffer.len(b))
	buffer.copy(n, 0, b)
	return n
end
function Engine.copy(_self: any, s: any): any
	local n = { pos = s.pos, conv = {}, mem = {}, keys = {}, values = {} } :: any
	for i, b in s.conv do n.conv[i] = clone(b) end
	for i, heads in s.mem do
		local t = {}
		for h, m in heads do t[h] = { S = clone(m.S), c = m.c, k = table.clone(m.k), d = table.clone(m.d) } end
		n.mem[i] = t
	end
	for i, t in s.keys do
		n.keys[i], n.values[i] = {}, {}
		for kv, b in t do n.keys[i][kv], n.values[i][kv] = clone(b), clone(s.values[i][kv]) end
	end
	return n
end

-- Rebuilds a memory that was worked out ahead of time (tools/states.py), just this worker's share.
function Engine.restore(self: any, read: (number, number) -> (buffer, number), saved: any, rest: () -> ()): any
	local s = Engine.state(self)
	s.pos = saved.pos
	local hLo, hHi = share(16, self.comm.id, self.comm.count)
	for i = 1, LAYERS do
		local l, from = self.layers[i], saved.layers[i]
		if l.linear then
			for h = hLo, hHi - 1 do
				local q, qo = read(from.S.q + h * 32768, 32768)
				local k, ko = read(from.S.s + h * 512, 512)
				local S = s.mem[i][h - hLo + 1].S
				for row = 0, 127 do
					local scale = buffer.readf32(k, ko + row * 4)
					for v = 0, 127 do
						buffer.writef32(S, (v // 3 * 128 + row) * 12 + v % 3 * 4, buffer.readi16(q, qo + (row * 128 + v) * 2) * scale)
					end
				end
			end
			local lo, hi = l.qkv.lo * 12, l.qkv.hi * 12
			local b, o = read(from.conv + lo * 12, (hi - lo) * 12)
			buffer.copy(s.conv[i], 0, b, o, (hi - lo) * 12)
		else
			for kv in s.keys[i] do
				for _, which in { "K", "V" } do
					local set = if which == "K" then s.keys[i] else s.values[i]
					local n = 64
					while n < saved.pos + 1 do n *= 2 end
					local out = buffer.create(n * 1056)
					local q, qo = read(from[which].q + (kv - 1) * saved.pos * 512, saved.pos * 512)
					local k, ko = read(from[which].s + (kv - 1) * saved.pos * 4, saved.pos * 4)
					for t = 0, saved.pos - 1 do
						local scale = buffer.readf32(k, ko + t * 4)
						for c = 0, 255 do buffer.writef32(out, t * 1056 + c * 4, buffer.readi16(q, qo + (t * 256 + c) * 2) * scale) end
					end
					set[kv] = out
				end
			end
		end
		rest()
	end
	return s
end

local function normalize(x: buffer, w: buffer, out: buffer, from: number, n: number)
	local sum = 0
	for o = from, from + n * 4 - 4, 4 do local v = buffer.readf32(x, o); sum += v * v end
	local k = 1 / sqrt(sum / n + 1e-6)
	for i = 0, n * 4 - 4, 4 do
		buffer.writef32(out, from + i, buffer.readf32(x, from + i) * k * (1 + buffer.readf32(w, i)))
	end
end

-- One head of the linear attention. The last word-piece's change to S is still pending in m.k and
-- m.d; it is written while S is read for this one, and S's decay is kept apart in m.c.
local function remember(m: any, mix: buffer, head: number, g: number, beta: number, norm: buffer, out: buffer, kt: { number }, qt: { number }, A: { vector }, B: { vector })
	local qo, ko, vo, zo = head * 512, 8192 + head * 512, 16384 + head * 512, 24576 + head * 512
	local qq, kk = 1e-6, 1e-6
	for i = 1, 128 do
		local q, k = buffer.readf32(mix, qo + i * 4 - 4), buffer.readf32(mix, ko + i * 4 - 4)
		qt[i] = q; kt[i] = k
		qq += q * q; kk += k * k
	end
	qq = 1 / sqrt(qq * 128); kk = 1 / sqrt(kk)
	local qk = 0
	for i = 1, 128 do
		local q, k = qt[i] * qq, kt[i] * kk
		qt[i] = q; kt[i] = k
		qk += q * k
	end
	local S: buffer, kp: { number }, dp: { vector } = m.S, m.k, m.d
	local c = m.c
	local o = 0
	if c < 1e-9 then -- fold the decay back in before numbers get too large
		for j = 0, 43 * 128 * 12 - 12, 12 do
			local v: vector = buffer.readvectorf32x3(S, j) * c
			buffer.writevectorf32x3(S, j, v)
		end
		for j = 1, 43 do dp[j] *= c end
		c = 1
	end
	for j = 1, 43 do
		local d: vector, a: vector, b: vector = dp[j], ZERO, ZERO
		for i = 1, 128, 4 do
			local s0: vector = buffer.readvectorf32x3(S, o) + d * kp[i]
			local s1: vector = buffer.readvectorf32x3(S, o + 12) + d * kp[i + 1]
			local s2: vector = buffer.readvectorf32x3(S, o + 24) + d * kp[i + 2]
			local s3: vector = buffer.readvectorf32x3(S, o + 36) + d * kp[i + 3]
			buffer.writevectorf32x3(S, o, s0)
			buffer.writevectorf32x3(S, o + 12, s1)
			buffer.writevectorf32x3(S, o + 24, s2)
			buffer.writevectorf32x3(S, o + 36, s3)
			a += s0 * kt[i] + s1 * kt[i + 1] + s2 * kt[i + 2] + s3 * kt[i + 3]
			b += s0 * qt[i] + s1 * qt[i + 1] + s2 * qt[i + 2] + s3 * qt[i + 3]
			o += 48
		end
		A[j] = a; B[j] = b
	end
	c *= g
	local ic, sum = 1 / c, 0
	for j = 1, 43 do
		local vj = vo + j * 12 - 12
		local v: vector = vector.create(buffer.readf32(mix, vj), buffer.readf32(mix, vj + 4), if j < 43 then buffer.readf32(mix, vj + 8) else 0)
		local d: vector = (v - A[j] * c) * beta
		dp[j] = d * ic
		local r: vector = B[j] * c + d * qk
		B[j] = r
		sum += vector.dot(r, r)
	end
	for i = 1, 128 do kp[i] = kt[i] end
	m.c = c
	local n = 1 / sqrt(sum / 128 + 1e-6)
	for i = 0, 127 do
		local r: vector = B[i // 3 + 1]
		local lane = i % 3
		local v = if lane == 0 then r.x elseif lane == 1 then r.y else r.z
		local z = buffer.readf32(mix, zo + i * 4)
		buffer.writef32(out, head * 512 + i * 4, v * n * buffer.readf32(norm, i * 4) * z / (1 + exp(-z)))
	end
end

local function linear(self: any, l: any, i: number, state: any)
	local comm: Comm, h: buffer, mix: buffer = self.comm, self.h, self.mix
	Kernel.round(h, DIM, self.xi, self.xs)
	Kernel.mul(l.qkv, self.xi, self.xs, mix, 0)
	Kernel.mul(l.z, self.xi, self.xs, mix, 24576)
	-- short convolution over the last four word-pieces, then SiLU
	local past: buffer, w: buffer, p = state.conv[i], l.conv, 0
	for r = l.qkv.lo * 12, l.qkv.hi * 12 - 1 do
		local a, b, c, d = buffer.readf32(past, p), buffer.readf32(past, p + 4), buffer.readf32(past, p + 8), buffer.readf32(mix, r * 4)
		buffer.writef32(past, p, b); buffer.writef32(past, p + 4, c); buffer.writef32(past, p + 8, d)
		local wo = r * 16
		local v = a * buffer.readf32(w, wo) + b * buffer.readf32(w, wo + 4) + c * buffer.readf32(w, wo + 8) + d * buffer.readf32(w, wo + 12)
		buffer.writef32(mix, r * 4, v / (1 + exp(-v)))
		p += 12
	end
	comm.swap(mix, self.rQkv)
	comm.swap(mix, self.rZ)
	local lo, hi = share(16, comm.id, comm.count)
	for head = lo, hi - 1 do
		local a, b, o = 0, 0, head * DIM * 4
		for c = 0, DIM * 4 - 4, 4 do
			local v = buffer.readf32(h, c)
			a += v * buffer.readf32(l.a, o + c)
			b += v * buffer.readf32(l.b, o + c)
		end
		a += buffer.readf32(l.dt, head * 4)
		local soft = if a > 30 then a else log(1 + exp(a))
		remember(state.mem[i][head - lo + 1], mix, head, exp(-exp(buffer.readf32(l.alog, head * 4)) * soft), 1 / (1 + exp(-b)), l.norm, self.o, self.kt, self.qt, self.A, self.B)
	end
	comm.swap(self.o, self.rO)
end

local function rotate(b: buffer, at: number, pos: number, inv: { number })
	for i = 0, 31 do
		local f = pos * inv[i + 1]
		local c, s = cos(f), sin(f)
		local x, y = buffer.readf32(b, at + i * 4), buffer.readf32(b, at + 128 + i * 4)
		buffer.writef32(b, at + i * 4, x * c - y * s)
		buffer.writef32(b, at + 128 + i * 4, y * c + x * s)
	end
end

local function rms(b: buffer, at: number, w: buffer)
	local sum = 0
	for o = at, at + 1020, 4 do local v = buffer.readf32(b, o); sum += v * v end
	local k = 1 / sqrt(sum / 256 + 1e-6)
	for o = 0, 1020, 4 do buffer.writef32(b, at + o, buffer.readf32(b, at + o) * k * (1 + buffer.readf32(w, o))) end
end

local ROW = 1056 -- one stored key or value: 256 numbers padded to 88 vectors
local function attend(q: { vector }, K: buffer, V: buffer, n: number, out: { vector })
	local score, top = table.create(n, 0), -math.huge
	for t = 1, n do
		local o, a = (t - 1) * ROW, ZERO
		for j = 1, 88, 4 do
			a += buffer.readvectorf32x3(K, o) * q[j] + buffer.readvectorf32x3(K, o + 12) * q[j + 1] + buffer.readvectorf32x3(K, o + 24) * q[j + 2] + buffer.readvectorf32x3(K, o + 36) * q[j + 3]
			o += 48
		end
		local s = (a.x + a.y + a.z) / 16
		score[t] = s
		if s > top then top = s end
	end
	local total, used, weight = 0, {}, {}
	for t = 1, n do
		local e = exp(score[t] - top)
		total += e
		if e > 1e-6 then table.insert(used, (t - 1) * ROW); table.insert(weight, e) end
	end
	local k = 1 / total
	for j = 1, 88 do
		local a, jo = ZERO, j * 12 - 12
		for u, o in used do a += buffer.readvectorf32x3(V, o + jo) * weight[u] end
		out[j] = a * k
	end
end

local function store(b: buffer, pos: number, src: buffer, at: number): buffer
	if (pos + 1) * ROW > buffer.len(b) then
		local n = buffer.create(buffer.len(b) * 2)
		buffer.copy(n, 0, b)
		b = n
	end
	buffer.copy(b, pos * ROW, src, at, 1024)
	return b
end

local function full(self: any, l: any, i: number, state: any)
	local comm: Comm, b: buffer, o: buffer = self.comm, self.full, self.o
	Kernel.round(self.h, DIM, self.xi, self.xs)
	Kernel.mul(l.q, self.xi, self.xs, b, 0)
	Kernel.mul(l.k, self.xi, self.xs, b, 4104 * 4)
	Kernel.mul(l.v, self.xi, self.xs, b, 4620 * 4)
	comm.swap(b, self.rQ); comm.swap(b, self.rK); comm.swap(b, self.rV)
	local pos = state.pos
	for kv, K in state.keys[i] do
		local ko, vo = 4104 * 4 + (kv - 1) * 1024, 4620 * 4 + (kv - 1) * 1024
		rms(b, ko, l.kn)
		rotate(b, ko, pos, self.inv)
		state.keys[i][kv] = store(K, pos, b, ko)
		state.values[i][kv] = store(state.values[i][kv], pos, b, vo)
	end
	local lo, hi = share(8, comm.id, comm.count)
	local q, r = table.create(88, ZERO), table.create(88, ZERO)
	for head = lo, hi - 1 do
		local at = head * 2048
		rms(b, at, l.qn)
		rotate(b, at, pos, self.inv)
		for j = 1, 85 do q[j] = buffer.readvectorf32x3(b, at + j * 12 - 12) end
		q[86] = vector.create(buffer.readf32(b, at + 1020), 0, 0)
		local kv = head // 4 + 1
		attend(q, state.keys[i][kv], state.values[i][kv], pos + 1, r)
		for c = 0, 255 do
			local v: vector, lane = r[c // 3 + 1], c % 3
			local n = if lane == 0 then v.x elseif lane == 1 then v.y else v.z
			buffer.writef32(o, head * 1024 + c * 4, n / (1 + exp(-buffer.readf32(b, at + 1024 + c * 4))))
		end
	end
	comm.swap(o, self.rO2)
end

local function add(x: buffer, y: buffer)
	for o = 0, DIM * 4 - 4, 4 do buffer.writef32(x, o, buffer.readf32(x, o) + buffer.readf32(y, o)) end
end

-- Feeds one word-piece. With `want`, this worker's part of the scores ends up in self.logits.
function Engine.step(self: any, state: any, token: number, want: boolean?)
	local comm: Comm, x: buffer, h: buffer = self.comm, self.x, self.h
	local words, block = self.words, token // 12
	local owner = {}
	for w = 1, comm.count do
		local lo, hi = share(words.blocks, w, comm.count)
		local mine = block >= lo and block < hi
		table.insert(owner, 0); table.insert(owner, if mine then DIM * 4 else 0)
		if mine and w == comm.id then Kernel.row(words, token, x) end
	end
	comm.swap(x, owner)
	for i = 1, LAYERS do
		local l = self.layers[i]
		normalize(x, l.norm1, h, 0, DIM)
		if l.linear then linear(self, l, i, state) else full(self, l, i, state) end
		Kernel.round(self.o, 2048, self.xi, self.xs)
		Kernel.mul(l.out, self.xi, self.xs, self.y, 0)
		comm.swap(self.y, self.rY)
		add(x, self.y)
		normalize(x, l.norm2, h, 0, DIM)
		Kernel.round(h, DIM, self.xi, self.xs)
		local g: buffer, u: buffer = self.g, self.u
		Kernel.mul(l.gate, self.xi, self.xs, g, 0)
		Kernel.mul(l.up, self.xi, self.xs, u, 0)
		for o = l.gate.lo * 48, l.gate.hi * 48 - 4, 4 do
			local v = buffer.readf32(g, o)
			buffer.writef32(g, o, v / (1 + exp(-v)) * buffer.readf32(u, o))
		end
		comm.swap(g, self.rG)
		Kernel.round(g, FFN, self.xi, self.xs)
		Kernel.mul(l.down, self.xi, self.xs, self.y, 0)
		comm.swap(self.y, self.rY)
		add(x, self.y)
		if self.trace then self.trace(i, x) end
	end
	state.pos += 1
	if want then
		normalize(x, self.norm, h, 0, DIM)
		Kernel.round(h, DIM, self.xi, self.xs)
		Kernel.mul(words, self.xi, self.xs, self.logits, 0)
	end
end

-- The `k` best word-pieces over all workers, best first: { {id, score}, ... }. `adjust` can change a score.
function Engine.best(self: any, k: number, adjust: ((id: number, score: number) -> number)?): { { number } }
	local comm: Comm, words, logits: buffer = self.comm, self.words, self.logits
	local list, floorScore = {}, -math.huge
	local from, to = words.lo * 12, math.min(words.hi * 12, self.vocab)
	for id = from, to - 1 do
		local s = buffer.readf32(logits, id * 4)
		if s > floorScore then
			if adjust then s = adjust(id, s) end
			if s > floorScore then
				local at = #list + 1
				while at > 1 and list[at - 1][2] < s do at -= 1 end
				table.insert(list, at, { id, s })
				if #list > k then list[k + 1] = nil end
				if #list == k then floorScore = list[k][2] end
			end
		end
	end
	local all, r = buffer.create(k * 16 * comm.count), {}
	for w = 1, comm.count do table.insert(r, (w - 1) * k * 16); table.insert(r, w * k * 16) end
	for i = 1, k do
		local e = list[i] or { -1, -math.huge }
		local o = ((comm.id - 1) * k + i - 1) * 16
		buffer.writef64(all, o, e[1]); buffer.writef64(all, o + 8, e[2])
	end
	comm.swap(all, r)
	local out = {}
	for o = 0, buffer.len(all) - 16, 16 do
		local id = buffer.readf64(all, o)
		if id >= 0 then table.insert(out, { id, buffer.readf64(all, o + 8) }) end
	end
	table.sort(out, function(a, b) return if a[2] == b[2] then a[1] < b[1] else a[2] > b[2] end)
	for i = #out, k + 1, -1 do out[i] = nil end
	return out
end

return Engine
