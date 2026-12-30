--!native
--!strict
--!optimize 2
-- Qwen3.5 (text part) one word-piece at a time, split over several workers. Every worker runs
-- the same steps on its own rows and heads and swaps results through `comm.swap`, so all of
-- them hold the same numbers and choose the same next word-piece.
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

local function threes(b: buffer): { { vector } } -- 16 rows of 1024 numbers as vectors, the last one padded
	local rows = {}
	for r = 0, 15 do
		local t, o = table.create(342, ZERO), r * DIM * 4
		for j = 0, 341 do t[j + 1] = vector.create(buffer.readf32(b, o + j * 12), if j < 341 then buffer.readf32(b, o + j * 12 + 4) else 0, if j < 341 then buffer.readf32(b, o + j * 12 + 8) else 0) end
		rows[r + 1] = t
	end
	return rows
end

function Engine.new(source: any, comm: Comm, kernel: any): any -- kernel: Kernel, or Columns without machine code
	local self = setmetatable({ kernel = kernel }, Engine) :: any
	local Kernel = kernel
	self.comm = comm
	self.vocab = source.vocab
	local id, count = comm.id, comm.count
	local function matrix(name: string) return Kernel.matrix(source, name, share(source.tensors[name].blocks, id, count)) end
	self.layers = table.create(LAYERS)
	for i = 0, LAYERS - 1 do
		local p, l = `layers.{i}.`, {} :: any
		l.norm1, l.norm2 = source.floats(p .. "input_layernorm.weight"), source.floats(p .. "post_attention_layernorm.weight")
		l.gate, l.up, l.down = matrix(p .. "mlp.gate_proj.weight"), matrix(p .. "mlp.up_proj.weight"), matrix(p .. "mlp.down_proj.weight")
		if i % 4 ~= 3 then
			p ..= "linear_attn."
			l.linear = true
			l.qkv, l.z, l.out = matrix(p .. "in_proj_qkv.weight"), matrix(p .. "in_proj_z.weight"), matrix(p .. "out_proj.weight")
			l.a, l.b = threes(source.floats(p .. "in_proj_a.weight")), threes(source.floats(p .. "in_proj_b.weight"))
			local conv = source.floats(p .. "conv1d.weight")
			l.conv, l.norm = { {}, {}, {}, {} }, source.floats(p .. "norm.weight")
			for row = l.qkv.lo * 12, l.qkv.hi * 12 - 1, 3 do
				for t = 0, 3 do table.insert(l.conv[t + 1], vector.create(buffer.readf32(conv, row * 16 + t * 4), buffer.readf32(conv, row * 16 + 16 + t * 4), buffer.readf32(conv, row * 16 + 32 + t * 4))) end
			end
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
	self.input, self.rough, self.hv = Kernel.input(FFN), Kernel.input(DIM), table.create(342, ZERO)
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

-- One head's memory, 128 keys x 43 vectors (128 values), as 16 blocks of 8 keys -> 43 -> 8: short tables with
-- fixed places, which cost the least to read and write.
local function memory(): { { { vector } } }
	local S = table.create(16)
	for b = 1, 16 do
		local block = table.create(43)
		for j = 1, 43 do block[j] = table.create(8, ZERO) end
		S[b] = block
	end
	return S
end
local function again(S: { { { vector } } }): { { { vector } } }
	local n = table.create(16)
	for b, block in S do
		local new = table.create(43)
		for j, t in block do new[j] = table.clone(t) end
		n[b] = new
	end
	return n
end

-- A conversation's memory. Copy it to branch from a shared beginning.
function Engine.state(self: any): any
	local s = { pos = 0, conv = {}, mem = {}, keys = {}, values = {} } :: any
	local hLo, hHi = share(16, self.comm.id, self.comm.count)
	local fLo, fHi = share(8, self.comm.id, self.comm.count)
	for i = 1, LAYERS do
		local l = self.layers[i]
		if l.linear then
			s.conv[i] = { table.create((l.qkv.hi - l.qkv.lo) * 4, ZERO), table.create((l.qkv.hi - l.qkv.lo) * 4, ZERO), table.create((l.qkv.hi - l.qkv.lo) * 4, ZERO) }
			local heads = {}
			for h = hLo, hHi - 1 do
				heads[h - hLo + 1] = { S = memory(), c = 1, k = table.create(128, 0), d = table.create(43, ZERO) }
			end
			s.mem[i] = heads
		else
			s.keys[i], s.values[i] = {}, {}
			for kv = 0, 1 do
				if fLo < (kv + 1) * 4 and fHi > kv * 4 then
					s.keys[i][kv + 1], s.values[i][kv + 1] = {}, {} -- 256 numbers for each word-piece, as 86 vectors in two tables: 64 and 22 (anything over 64 costs 256)
				end
			end
		end
	end
	return s
end

function Engine.copy(_self: any, s: any): any
	local n = { pos = s.pos, conv = {}, mem = {}, keys = {}, values = {} } :: any
	for i, t in s.conv do n.conv[i] = { table.clone(t[1]), table.clone(t[2]), table.clone(t[3]) } end
	for i, heads in s.mem do
		local t = {}
		for h, m in heads do t[h] = { S = again(m.S), c = m.c, k = table.clone(m.k), d = table.clone(m.d) } end
		n.mem[i] = t
	end
	for i, t in s.keys do
		n.keys[i], n.values[i] = {}, {}
		for kv, list in t do n.keys[i][kv], n.values[i][kv] = table.clone(list), table.clone(s.values[i][kv]) end -- the tables in them never change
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
					local block, at, o = S[row // 8 + 1], row % 8 + 1, qo + row * 256
					for j = 0, 42 do
						block[j + 1][at] = vector.create(buffer.readi16(q, o), buffer.readi16(q, o + 2), if j < 42 then buffer.readi16(q, o + 4) else 0) * scale
						o += 6
					end
				end
			end
			local lo, hi = l.qkv.lo * 12, l.qkv.hi * 12
			local b, o = read(from.conv + lo * 12, (hi - lo) * 12)
			for j = 0, (hi - lo) // 3 - 1 do
				local at = o + j * 36
				for t = 0, 2 do s.conv[i][t + 1][j + 1] = vector.create(buffer.readf32(b, at + t * 4), buffer.readf32(b, at + 12 + t * 4), buffer.readf32(b, at + 24 + t * 4)) end
			end
		else
			for kv in s.keys[i] do
				for _, which in { "K", "V" } do
					local set = if which == "K" then s.keys[i] else s.values[i]
					local out = table.create(saved.pos * 2 + 128)
					local q, qo = read(from[which].q + (kv - 1) * saved.pos * 512, saved.pos * 512)
					local k, ko = read(from[which].s + (kv - 1) * saved.pos * 4, saved.pos * 4)
					for t = 0, saved.pos - 1 do
						local scale = buffer.readf32(k, ko + t * 4)
						local row, more, o = table.create(64, ZERO), table.create(22, ZERO), qo + t * 512
						for j = 1, 85 do
							local v = vector.create(buffer.readi16(q, o), buffer.readi16(q, o + 2), buffer.readi16(q, o + 4)) * scale
							if j <= 64 then row[j] = v else more[j - 64] = v end
							o += 6
						end
						more[22] = vector.create(buffer.readi16(q, o) * scale, 0, 0)
						out[t * 2 + 1], out[t * 2 + 2] = row, more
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
	local S: { { { vector } } }, kp: { number }, dp: { vector } = m.S, m.k, m.d
	local c = m.c
	if c < 1e-9 then -- fold the decay back in before numbers get too large
		for _, block in S do for _, t in block do for i, v: vector in t do t[i] = v * c end end end
		for j = 1, 43 do dp[j] *= c end
		c = 1
	end
	for j = 1, 43 do A[j] = ZERO; B[j] = ZERO end
	for b, block in S do
		local i = b * 8 - 8
		local p1, p2, p3, p4, p5, p6, p7, p8 = kp[i + 1], kp[i + 2], kp[i + 3], kp[i + 4], kp[i + 5], kp[i + 6], kp[i + 7], kp[i + 8]
		local k1, k2, k3, k4, k5, k6, k7, k8 = kt[i + 1], kt[i + 2], kt[i + 3], kt[i + 4], kt[i + 5], kt[i + 6], kt[i + 7], kt[i + 8]
		local q1, q2, q3, q4, q5, q6, q7, q8 = qt[i + 1], qt[i + 2], qt[i + 3], qt[i + 4], qt[i + 5], qt[i + 6], qt[i + 7], qt[i + 8]
		for j, t: { vector } in block do
			local d: vector = dp[j]
			local s1: vector, s2: vector, s3: vector, s4: vector = t[1] + d * p1, t[2] + d * p2, t[3] + d * p3, t[4] + d * p4
			local s5: vector, s6: vector, s7: vector, s8: vector = t[5] + d * p5, t[6] + d * p6, t[7] + d * p7, t[8] + d * p8
			t[1] = s1; t[2] = s2; t[3] = s3; t[4] = s4; t[5] = s5; t[6] = s6; t[7] = s7; t[8] = s8
			A[j] += s1 * k1 + s2 * k2 + s3 * k3 + s4 * k4 + s5 * k5 + s6 * k6 + s7 * k7 + s8 * k8
			B[j] += s1 * q1 + s2 * q2 + s3 * q3 + s4 * q4 + s5 * q5 + s6 * q6 + s7 * q7 + s8 * q8
		end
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
	local Kernel = self.kernel
	local comm: Comm, h: buffer, mix: buffer = self.comm, self.h, self.mix
	Kernel.round(h, DIM, self.input)
	-- short convolution over the last four word-pieces, then SiLU
	Kernel.mul(l.qkv, self.input, mix, 0)
	Kernel.mul(l.z, self.input, mix, 24576)
	local past, w: { { vector } } = state.conv[i], l.conv
	local a, b, c = past[1], past[2], past[3]
	local w1, w2, w3, w4 = w[1], w[2], w[3], w[4]
	past[1], past[2], past[3] = b, c, a -- the oldest is written over
	local o = l.qkv.lo * 48
	for j = 1, #w1 do
		local new: vector = buffer.readvectorf32x3(mix, o)
		local v: vector = a[j] * w1[j] + b[j] * w2[j] + c[j] * w3[j] + new * w4[j]
		a[j] = new
		local x, y, z = v.x, v.y, v.z
		buffer.writef32(mix, o, x / (1 + exp(-x))); buffer.writef32(mix, o + 4, y / (1 + exp(-y))); buffer.writef32(mix, o + 8, z / (1 + exp(-z)))
		o += 12
	end
	comm.swap(mix, self.rQkv)
	comm.swap(mix, self.rZ)
	local lo, hi = share(16, comm.id, comm.count)
	local hv: { vector } = self.hv
	for j = 1, 341 do hv[j] = buffer.readvectorf32x3(h, j * 12 - 12) end
	hv[342] = vector.create(buffer.readf32(h, 4092), 0, 0)
	for head = lo, hi - 1 do
		local va: vector, vb: vector, la: { vector }, lb: { vector } = ZERO, ZERO, l.a[head + 1], l.b[head + 1]
		for j, v: vector in hv do va += v * la[j]; vb += v * lb[j] end
		local a, b = va.x + va.y + va.z, vb.x + vb.y + vb.z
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

-- What q remembers: the values, added up by how well their keys fit. Columns has the same, written out.
local function attend(q: { vector }, K: { { vector } }, V: { { vector } }, out: { vector })
	local score, top, total = table.create(#K // 2, 0), -math.huge, 0
	for t = 1, #K // 2 do
		local a: vector = ZERO
		for j, v: vector in K[t * 2 - 1] do a += v * q[j] end
		for j, v: vector in K[t * 2] do a += v * q[j + 64] end
		score[t] = (a.x + a.y + a.z) / 16
		top = math.max(top, score[t])
	end
	for t, s in score do score[t] = exp(s - top); total += score[t] end
	for j = 1, 86 do out[j] = ZERO end
	for t, e in score do
		if e > 1e-6 then
			local w = e / total
			for j, v: vector in V[t * 2 - 1] do out[j] += v * w end
			for j, v: vector in V[t * 2] do out[j + 64] += v * w end
		end
	end
end

-- 256 numbers of b as 86 vectors, the last one padded.
local function vectors(b: buffer, at: number): { vector }
	local t = table.create(86, ZERO)
	for j = 1, 85 do t[j] = buffer.readvectorf32x3(b, at); at += 12 end
	t[86] = vector.create(buffer.readf32(b, at), 0, 0)
	return t
end

local function keep(list: { { vector } }, pos: number, b: buffer, at: number) -- the same in two tables
	local row, more = table.create(64, ZERO), table.create(22, ZERO)
	for j = 1, 64 do row[j] = buffer.readvectorf32x3(b, at); at += 12 end
	for j = 1, 21 do more[j] = buffer.readvectorf32x3(b, at); at += 12 end
	more[22] = vector.create(buffer.readf32(b, at), 0, 0)
	list[pos * 2 + 1], list[pos * 2 + 2] = row, more
end

local function full(self: any, l: any, i: number, state: any, only: boolean) -- only: just remember this word-piece
	local Kernel = self.kernel
	local comm: Comm, b: buffer, o: buffer = self.comm, self.full, self.o
	Kernel.round(self.h, DIM, self.input)
	if not only then Kernel.mul(l.q, self.input, b, 0) end
	Kernel.mul(l.k, self.input, b, 4104 * 4)
	Kernel.mul(l.v, self.input, b, 4620 * 4)
	if not only then comm.swap(b, self.rQ) end
	comm.swap(b, self.rK); comm.swap(b, self.rV)
	local pos = state.pos
	for kv, K in state.keys[i] do
		local ko, vo = 4104 * 4 + (kv - 1) * 1024, 4620 * 4 + (kv - 1) * 1024
		rms(b, ko, l.kn)
		rotate(b, ko, pos, self.inv)
		keep(K, pos, b, ko); keep(state.values[i][kv], pos, b, vo)
	end
	if only then return end
	local lo, hi = share(8, comm.id, comm.count)
	local r, look = table.create(86, ZERO), Kernel.attend or attend
	for head = lo, hi - 1 do
		local at = head * 2048
		rms(b, at, l.qn)
		rotate(b, at, pos, self.inv)
		local kv = head // 4 + 1
		look(vectors(b, at), state.keys[i][kv], state.values[i][kv], r)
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

-- Feeds one word-piece. With `want`, this worker's part of the scores ends up in self.logits, or the best of them
-- in self.few.
function Engine.step(self: any, state: any, token: number, want: boolean?)
	local Kernel, comm: Comm, x: buffer, h: buffer = self.kernel, self.comm, self.x, self.h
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
		local last = i == LAYERS and not want -- nothing reads what the last layer says about this one
		if l.linear then linear(self, l, i, state) else full(self, l, i, state, last) end
		if last then break end
		Kernel.round(self.o, 2048, self.input)
		Kernel.mul(l.out, self.input, self.y, 0)
		comm.swap(self.y, self.rY)
		add(x, self.y)
		normalize(x, l.norm2, h, 0, DIM)
		Kernel.round(h, DIM, self.input)
		local g: buffer, u: buffer = self.g, self.u
		Kernel.mul(l.gate, self.input, g, 0)
		Kernel.mul(l.up, self.input, u, 0)
		for o = l.gate.lo * 48, l.gate.hi * 48 - 4, 4 do
			local v = buffer.readf32(g, o)
			buffer.writef32(g, o, v / (1 + exp(-v)) * buffer.readf32(u, o))
		end
		comm.swap(g, self.rG)
		Kernel.round(g, FFN, self.input)
		Kernel.mul(l.down, self.input, self.y, 0)
		comm.swap(self.y, self.rY)
		add(x, self.y)
		if self.trace then self.trace(i, x) end
	end
	state.pos += 1
	if want then
		normalize(x, self.norm, h, 0, DIM)
		if Kernel.best and not self.exact then
			self.few = Kernel.best(words, h, self.input, self.rough, words.lo * 12, math.min(words.hi * 12, self.vocab))
		else
			self.few = nil
			Kernel.round(h, DIM, self.input)
			Kernel.mul(words, self.input, self.logits, 0)
		end
	end
end

-- The `k` best word-pieces over all workers, best first: { {id, score}, ... }. `adjust` can change a score.
function Engine.best(self: any, k: number, adjust: ((id: number, score: number) -> number)?): { { number } }
	local comm: Comm, words, logits: buffer = self.comm, self.words, self.logits
	local list, floorScore = {}, -math.huge
	local from, to = words.lo * 12, math.min(words.hi * 12, self.vocab)
	local few: { { number } }? = self.few
	for i = if few then 1 else from, if few then #few else to - 1 do
		local id = if few then few[i][1] else i
		local s = if few then few[i][2] else buffer.readf32(logits, id * 4)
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
