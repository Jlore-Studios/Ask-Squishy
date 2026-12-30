--!strict
--!optimize 2
-- Written by tools/columns.py. Matrix x vector for servers without machine code, where every instruction costs
-- the same few nanoseconds whatever it does. So each one has to do as much as it can: a vector holds six
-- weights (three lanes, two whole numbers in each: low + 32768 * high) and a multiply works on all six.
-- Weights are kept in small tables, 6 rows of 64 columns each, and read from front to back: a live server's memory is slow, and 64 lists side by side are more than a processor reads ahead for
-- (measured there on 2026-12-28: 3.6 ns a weight side by side, 2.65 in small tables). table.unpack puts a whole
-- table into local variables at once, which costs about half of reading its 64 vectors one by one. The word list is
-- kept the other way round, 64 vectors of one column in a table, because its first look leaves out most columns.
-- 64 vectors are 1024 bytes, the most that Luau packs tightly: Roblox gives anything larger 4096 (measured 2026-12-29). With
-- the four scales in the same table the model needed 3 GB more and could not start.
-- At most 8 columns are summed at a time: 31 * 63 * 8 stays below half of 32768, so the low number can be told
-- from the high one. A lane keeps 24 bits, so the low number loses a little to rounding. Short sums, a small
-- distance and adding in pairs keep that down (tools/rounding.py: what it does to the answers).
-- Adding BIG and taking it away again leaves the high numbers. The four sums of a group are added to one BIG in
-- turn, so that it is added once and not four times.
local Columns = {}
local L = 32768
local B = 1.5 * 2 ^ 23 * L
local BIG = vector.create(B, B, B) -- adding and taking it away leaves whole multiples of L
local ZERO = vector.zero
local floor, abs = math.floor, math.abs

-- tiles[pair of groups][six rows]: 64 columns. scales[pair]: low and high of the first 32 columns, then of the others, each [six rows].
-- words[64 vectors of rows][column], and low and high [64 vectors of rows][group] are the same for the word list.
export type Matrix = { rows: number, cols: number, lo: number, hi: number, n: number, tiles: { { { vector } } }?, scales: { { { vector } } }, words: { { { vector } } }, low: { { { vector } } }, high: { { { vector } } }, none: { vector } }
export type Picks = { all: { number }, count: { number }, col: { number }, x: { number }, k: { number } }

local TRIPLE: { vector } = {}
local function triples()
	if #TRIPLE > 0 then return end
	TRIPLE = table.create(262144, ZERO)
	local i = 0
	for c = -32, 31 do for b = -32, 31 do for a = -32, 31 do i += 1; TRIPLE[i] = vector.create(a, b, c) end end end
end
-- source.raw(t, lo, hi, each, scales): each(first block, how many, buffer, offset, bytes a block), 9 bytes a column; then the scales
local function unit(b: buffer, at: number, by: number): vector return vector.create(buffer.readu16(b, at) * by, buffer.readu16(b, at + 2) * by, buffer.readu16(b, at + 4) * by) end
local function byColumn(source: any, t: any, lo: number, hi: number, m: any)
	local cols, groups, T = t.cols, t.cols // 32, TRIPLE
	local words, low, high = {}, {}, {}
	local function new(n: number) local a = table.create(n); for i = 1, n do a[i] = table.create(64, ZERO) end return a end
	for part = 1, math.ceil(m.n / 64) do words[part], low[part], high[part] = new(cols), new(groups), new(groups) end
	source.raw(t, lo, hi, function(block: number, count: number, b: buffer, o: number, step: number)
		for i = 0, count - 1 do
			local v, at = (block - lo + i) * 2, o + i * step
			local r = v % 64 + 1
			for _, column in words[v // 64 + 1] do -- 72 bits: four times three weights of 6 bits
				local x, y = buffer.readu32(b, at), buffer.readu32(b, at + 4)
				column[r] = T[x % 262144 + 1] + T[x // 262144 + y % 16 * 16384 + 1] * L
				column[r + 1] = T[y // 16 % 262144 + 1] + T[y // 4194304 + buffer.readu8(b, at + 8) * 1024 + 1] * L
				at += 9
			end
		end
	end, function(block: number, b: buffer, o: number)
		local v = (block - lo) * 2
		local part, r = v // 64 + 1, v % 64 + 1
		for g = 1, groups do
			for i = r, r + 1 do
				low[part][g][i], high[part][g][i] = unit(b, o, t.unit), unit(b, o + 6, t.unit / L)
				o += 12
			end
		end
	end)
	m.words, m.low, m.high = words, low, high
end
local function byTile(source: any, t: any, lo: number, hi: number, m: any)
	local tiles, scales, T, n = table.create(t.cols // 64), table.create(t.cols // 64), TRIPLE, (hi - lo) * 2
	for pair = 1, t.cols // 64 do tiles[pair], scales[pair] = table.create(n), { table.create(n, ZERO), table.create(n, ZERO), table.create(n, ZERO), table.create(n, ZERO) } end
	source.raw(t, lo, hi, function(block: number, count: number, b: buffer, o: number, step: number)
		for i = 0, count - 1 do
			local at, r = o + i * step, (block - lo + i) * 2 + 1
			for _, column in tiles do
				local one, two = table.create(64, ZERO), table.create(64, ZERO)
				for c = 1, 64 do
					local x, y = buffer.readu32(b, at), buffer.readu32(b, at + 4)
					one[c] = T[x % 262144 + 1] + T[x // 262144 + y % 16 * 16384 + 1] * L
					two[c] = T[y // 16 % 262144 + 1] + T[y // 4194304 + buffer.readu8(b, at + 8) * 1024 + 1] * L
					at += 9
				end
				column[r], column[r + 1] = one, two
			end
		end
	end, function(block: number, b: buffer, o: number)
		local r = (block - lo) * 2 + 1
		for _, s in scales do
			for i = 1, 3, 2 do
				for half = r, r + 1 do
					s[i][half], s[i + 1][half] = unit(b, o, t.unit), unit(b, o + 6, t.unit / L)
					o += 12
				end
			end
		end
	end)
	m.tiles, m.scales = tiles, scales
end
function Columns.matrix(source: any, name: string, lo: number, hi: number): Matrix
	triples()
	local t = source.tensors[name]
	local m = { rows = t.rows, cols = t.cols, blocks = t.blocks, lo = lo, hi = hi, n = (hi - lo) * 2, none = table.create((hi - lo) * 2, ZERO) } :: any
	if name == "embed_tokens.weight" then byColumn(source, t, lo, hi, m) else byTile(source, t, lo, hi, m) end
	return m
end

-- Rounds x to +-63 in groups of 32. (Of the inputs of the layers 94 to 100% aren't zero, so none are left out.)
function Columns.round(x: buffer, n: number, p: Picks)
	local all, c = p.all, 0
	for g = 1, n // 32 do
		local o, top = g * 128 - 128, 1e-9
		for i = o, o + 124, 4 do
			local v = abs(buffer.readf32(x, i))
			if v > top then top = v end
		end
		local inv = 63 / top
		for i = o, o + 124, 4 do c += 1; all[c] = floor(buffer.readf32(x, i) * inv + 0.5) end
		p.k[g] = top / 63
	end
end
-- For the word list: only the columns with more than `skip` (not rounded, so times the scale of the group).
function Columns.pick(all: { number }, k: { number }, p: Picks, skip: number)
	local at, col, val = 0, p.col, p.x
	p.k = k
	for g = 1, #k do
		local many, limit = at, skip / k[g]
		for i = g * 32 - 31, g * 32 do
			local v = all[i]
			if v > limit or v < -limit then at += 1; col[at] = i; val[at] = v end
		end
		p.count[g] = at - many
	end
end
local part: any -- 64 vectors of rows of the word list
-- The best rows of m * x, for choosing the next word-piece: a rough look at all rows with the larger inputs only,
-- then the exact sums of the most promising. The LARGE largest inputs held the true first choice 315 times out of 315
-- and 97.9% of the best 20 (all inputs above 18 and 64 words, as before 2026-12-29: 98.0%, for a third more work).
local LARGE, FEW = 320, 96
function Columns.best(m: Matrix, x: buffer, exact: Picks, rough: Picks, from: number, to: number): { { number } }
	Columns.round(x, m.cols, exact)
	Columns.pick(exact.all, exact.k, exact, 0)
	local sizes = table.create(m.cols, 0)
	for i, v in exact.all do sizes[i] = abs(v) * exact.k[(i - 1) // 32 + 1] end
	table.sort(sizes)
	Columns.pick(exact.all, exact.k, rough, sizes[#sizes - LARGE])
	local ids, scores, least, where = {}, {}, -math.huge, 1
	local function look(id: number, s: number) -- keeps the FEW best, unsorted
		if id < from or id >= to then return end
		if #ids < FEW then table.insert(ids, id); table.insert(scores, s) else ids[where], scores[where] = id, s end
		if #ids == FEW then
			least = math.huge
			for i, v in scores do if v < least then least, where = v, i end end
		end
	end
	local id = m.lo * 12
	for n, w in m.words do
		-- All 32 columns of a group at once here: a low number too large for its place is rare, and costs one place
		-- among the best that are looked at exactly.
		local lo, hi = part(w, m.low[n], m.high[n], rough, 32)
		for v, a: vector in lo do
			local b: vector = hi[v]
			local s = a.x; if s > least then look(id, s) end
			s = a.y; if s > least then look(id + 1, s) end
			s = a.z; if s > least then look(id + 2, s) end
			s = b.x; if s > least then look(id + 3, s) end
			s = b.y; if s > least then look(id + 4, s) end
			s = b.z; if s > least then look(id + 5, s) end
			id += 6
		end
	end
	local col, val, out = exact.col, exact.x, {}
	for _, row in ids do
		local v, lane, upper = row // 6 - m.lo * 2, row % 3, row % 6 >= 3
		local n, r = v // 64 + 1, v % 64 + 1
		local w, scales, sum: vector, p = m.words[n], if upper then m.high[n] else m.low[n], ZERO, 0
		for g, many in exact.count do
			if g > #scales then break end
			local group: vector = ZERO
			for run = p + 1, p + many, 8 do
				local s: vector = ZERO
				for i = run, math.min(run + 7, p + many) do s += w[col[i]][r] * val[i] end
				local u: vector = s + BIG - BIG
				group += if upper then u else s - u
			end
			sum += group * exact.k[g] * scales[g][r]
			p += many
		end
		table.insert(out, { row, if lane == 0 then sum.x elseif lane == 1 then sum.y else sum.z })
	end
	return out
end

-- Is this faster here than Kernel? With machine code it isn't. Both do a small part of a real layer.
function Columns.faster(source: any, kernel: any): (boolean, number, number)
	local name = "layers.3.self_attn.v_proj.weight"
	local x, y, took = buffer.create(4096), buffer.create(2064), {}
	for i = 0, 1023 do buffer.writef32(x, i * 4, math.sin(i * i)) end
	for i, k in { kernel, Columns } do
		local m, input, best = k.matrix(source, name, 0, 12), k.input(1024), math.huge
		k.round(x, 1024, input)
		for _ = 1, 5 do local t = os.clock(); k.mul(m, input, y, 0); best = math.min(best, os.clock() - t) end
		took[i] = best / (12 * 12 * 1024) * 1e9
	end
	return took[2] < took[1], took[1], took[2]
end
function Columns.input(_most: number): Picks return { all = {}, count = {}, col = {}, x = {}, k = {} } end

local layer: any -- 64 columns of all rows
layer = function(tiles: { { vector } }, scales: { { vector } }, x: { number }, p: number, k: number, k2: number, lo: { vector }, hi: { vector })
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local x17, x18, x19, x20, x21, x22, x23, x24 = x[p + 17], x[p + 18], x[p + 19], x[p + 20], x[p + 21], x[p + 22], x[p + 23], x[p + 24]
	local x25, x26, x27, x28, x29, x30, x31, x32 = x[p + 25], x[p + 26], x[p + 27], x[p + 28], x[p + 29], x[p + 30], x[p + 31], x[p + 32]
	local x33, x34, x35, x36, x37, x38, x39, x40 = x[p + 33], x[p + 34], x[p + 35], x[p + 36], x[p + 37], x[p + 38], x[p + 39], x[p + 40]
	local x41, x42, x43, x44, x45, x46, x47, x48 = x[p + 41], x[p + 42], x[p + 43], x[p + 44], x[p + 45], x[p + 46], x[p + 47], x[p + 48]
	local x49, x50, x51, x52, x53, x54, x55, x56 = x[p + 49], x[p + 50], x[p + 51], x[p + 52], x[p + 53], x[p + 54], x[p + 55], x[p + 56]
	local x57, x58, x59, x60, x61, x62, x63, x64 = x[p + 57], x[p + 58], x[p + 59], x[p + 60], x[p + 61], x[p + 62], x[p + 63], x[p + 64]
	local BIG: vector, unpack = BIG, table.unpack
	local l1, u1, l2, u2 = scales[1], scales[2], scales[3], scales[4]
	for r, t in tiles do
		local w1: vector, w2: vector, w3: vector, w4: vector, w5: vector, w6: vector, w7: vector, w8: vector, w9: vector, w10: vector, w11: vector, w12: vector, w13: vector, w14: vector, w15: vector, w16: vector, w17: vector, w18: vector, w19: vector, w20: vector, w21: vector, w22: vector, w23: vector, w24: vector, w25: vector, w26: vector, w27: vector, w28: vector, w29: vector, w30: vector, w31: vector, w32: vector, w33: vector, w34: vector, w35: vector, w36: vector, w37: vector, w38: vector, w39: vector, w40: vector, w41: vector, w42: vector, w43: vector, w44: vector, w45: vector, w46: vector, w47: vector, w48: vector, w49: vector, w50: vector, w51: vector, w52: vector, w53: vector, w54: vector, w55: vector, w56: vector, w57: vector, w58: vector, w59: vector, w60: vector, w61: vector, w62: vector, w63: vector, w64: vector = unpack(t)
		local s1: vector = (((w1 * x1 + w2 * x2) + (w3 * x3 + w4 * x4)) + ((w5 * x5 + w6 * x6) + (w7 * x7 + w8 * x8)))
		local h1: vector = BIG + s1
		local s2: vector = (((w9 * x9 + w10 * x10) + (w11 * x11 + w12 * x12)) + ((w13 * x13 + w14 * x14) + (w15 * x15 + w16 * x16)))
		local h2: vector = h1 + s2
		local s3: vector = (((w17 * x17 + w18 * x18) + (w19 * x19 + w20 * x20)) + ((w21 * x21 + w22 * x22) + (w23 * x23 + w24 * x24)))
		local h3: vector = h2 + s3
		local s4: vector = (((w25 * x25 + w26 * x26) + (w27 * x27 + w28 * x28)) + ((w29 * x29 + w30 * x30) + (w31 * x31 + w32 * x32)))
		local h4: vector = h3 + s4
		local s5: vector = (((w33 * x33 + w34 * x34) + (w35 * x35 + w36 * x36)) + ((w37 * x37 + w38 * x38) + (w39 * x39 + w40 * x40)))
		local h5: vector = BIG + s5
		local s6: vector = (((w41 * x41 + w42 * x42) + (w43 * x43 + w44 * x44)) + ((w45 * x45 + w46 * x46) + (w47 * x47 + w48 * x48)))
		local h6: vector = h5 + s6
		local s7: vector = (((w49 * x49 + w50 * x50) + (w51 * x51 + w52 * x52)) + ((w53 * x53 + w54 * x54) + (w55 * x55 + w56 * x56)))
		local h7: vector = h6 + s7
		local s8: vector = (((w57 * x57 + w58 * x58) + (w59 * x59 + w60 * x60)) + ((w61 * x61 + w62 * x62) + (w63 * x63 + w64 * x64)))
		local h8: vector = h7 + s8
		lo[r] += (((s1 + s2) - (h2 - BIG)) + ((s3 + s4) - (h4 - h2))) * k * l1[r] + (((s5 + s6) - (h6 - BIG)) + ((s7 + s8) - (h8 - h6))) * k2 * l2[r]
		hi[r] += (h4 - BIG) * k * u1[r] + (h8 - BIG) * k2 * u2[r]
	end
end
-- `run`: how many columns are summed before the low and the high numbers are told apart.
part = function(w: { { vector } }, low: { { vector } }, high: { { vector } }, picks: Picks, run: number): ({ vector }, { vector })
	local BIG: vector, unpack, col, x, p = BIG, table.unpack, picks.col, picks.x, 0
	local lo, hi = table.create(64, ZERO), table.create(64, ZERO)
	for g, l in low do
		local h, k, stop = high[g], picks.k[g], p + picks.count[g]
		while p < stop do
			local last, f = math.min(p + run, stop), x[p + 1]
			local s1: vector, s2: vector, s3: vector, s4: vector, s5: vector, s6: vector, s7: vector, s8: vector, s9: vector, s10: vector, s11: vector, s12: vector, s13: vector, s14: vector, s15: vector, s16: vector, s17: vector, s18: vector, s19: vector, s20: vector, s21: vector, s22: vector, s23: vector, s24: vector, s25: vector, s26: vector, s27: vector, s28: vector, s29: vector, s30: vector, s31: vector, s32: vector, s33: vector, s34: vector, s35: vector, s36: vector, s37: vector, s38: vector, s39: vector, s40: vector, s41: vector, s42: vector, s43: vector, s44: vector, s45: vector, s46: vector, s47: vector, s48: vector, s49: vector, s50: vector, s51: vector, s52: vector, s53: vector, s54: vector, s55: vector, s56: vector, s57: vector, s58: vector, s59: vector, s60: vector, s61: vector, s62: vector, s63: vector, s64: vector
			do
				local w1: vector, w2: vector, w3: vector, w4: vector, w5: vector, w6: vector, w7: vector, w8: vector, w9: vector, w10: vector, w11: vector, w12: vector, w13: vector, w14: vector, w15: vector, w16: vector, w17: vector, w18: vector, w19: vector, w20: vector, w21: vector, w22: vector, w23: vector, w24: vector, w25: vector, w26: vector, w27: vector, w28: vector, w29: vector, w30: vector, w31: vector, w32: vector, w33: vector, w34: vector, w35: vector, w36: vector, w37: vector, w38: vector, w39: vector, w40: vector, w41: vector, w42: vector, w43: vector, w44: vector, w45: vector, w46: vector, w47: vector, w48: vector, w49: vector, w50: vector, w51: vector, w52: vector, w53: vector, w54: vector, w55: vector, w56: vector, w57: vector, w58: vector, w59: vector, w60: vector, w61: vector, w62: vector, w63: vector, w64: vector = unpack(w[col[p + 1]])
				s1 = w1 * f; s2 = w2 * f; s3 = w3 * f; s4 = w4 * f; s5 = w5 * f; s6 = w6 * f; s7 = w7 * f; s8 = w8 * f; s9 = w9 * f; s10 = w10 * f; s11 = w11 * f; s12 = w12 * f; s13 = w13 * f; s14 = w14 * f; s15 = w15 * f; s16 = w16 * f; s17 = w17 * f; s18 = w18 * f; s19 = w19 * f; s20 = w20 * f; s21 = w21 * f; s22 = w22 * f; s23 = w23 * f; s24 = w24 * f; s25 = w25 * f; s26 = w26 * f; s27 = w27 * f; s28 = w28 * f; s29 = w29 * f; s30 = w30 * f; s31 = w31 * f; s32 = w32 * f; s33 = w33 * f; s34 = w34 * f; s35 = w35 * f; s36 = w36 * f; s37 = w37 * f; s38 = w38 * f; s39 = w39 * f; s40 = w40 * f; s41 = w41 * f; s42 = w42 * f; s43 = w43 * f; s44 = w44 * f; s45 = w45 * f; s46 = w46 * f; s47 = w47 * f; s48 = w48 * f; s49 = w49 * f; s50 = w50 * f; s51 = w51 * f; s52 = w52 * f; s53 = w53 * f; s54 = w54 * f; s55 = w55 * f; s56 = w56 * f; s57 = w57 * f; s58 = w58 * f; s59 = w59 * f; s60 = w60 * f; s61 = w61 * f; s62 = w62 * f; s63 = w63 * f; s64 = w64 * f
			end
			for i = p + 2, last do
				f = x[i]
				local w1: vector, w2: vector, w3: vector, w4: vector, w5: vector, w6: vector, w7: vector, w8: vector, w9: vector, w10: vector, w11: vector, w12: vector, w13: vector, w14: vector, w15: vector, w16: vector, w17: vector, w18: vector, w19: vector, w20: vector, w21: vector, w22: vector, w23: vector, w24: vector, w25: vector, w26: vector, w27: vector, w28: vector, w29: vector, w30: vector, w31: vector, w32: vector, w33: vector, w34: vector, w35: vector, w36: vector, w37: vector, w38: vector, w39: vector, w40: vector, w41: vector, w42: vector, w43: vector, w44: vector, w45: vector, w46: vector, w47: vector, w48: vector, w49: vector, w50: vector, w51: vector, w52: vector, w53: vector, w54: vector, w55: vector, w56: vector, w57: vector, w58: vector, w59: vector, w60: vector, w61: vector, w62: vector, w63: vector, w64: vector = unpack(w[col[i]])
				s1 += w1 * f; s2 += w2 * f; s3 += w3 * f; s4 += w4 * f; s5 += w5 * f; s6 += w6 * f; s7 += w7 * f; s8 += w8 * f; s9 += w9 * f; s10 += w10 * f; s11 += w11 * f; s12 += w12 * f; s13 += w13 * f; s14 += w14 * f; s15 += w15 * f; s16 += w16 * f; s17 += w17 * f; s18 += w18 * f; s19 += w19 * f; s20 += w20 * f; s21 += w21 * f; s22 += w22 * f; s23 += w23 * f; s24 += w24 * f; s25 += w25 * f; s26 += w26 * f; s27 += w27 * f; s28 += w28 * f; s29 += w29 * f; s30 += w30 * f; s31 += w31 * f; s32 += w32 * f; s33 += w33 * f; s34 += w34 * f; s35 += w35 * f; s36 += w36 * f; s37 += w37 * f; s38 += w38 * f; s39 += w39 * f; s40 += w40 * f; s41 += w41 * f; s42 += w42 * f; s43 += w43 * f; s44 += w44 * f; s45 += w45 * f; s46 += w46 * f; s47 += w47 * f; s48 += w48 * f; s49 += w49 * f; s50 += w50 * f; s51 += w51 * f; s52 += w52 * f; s53 += w53 * f; s54 += w54 * f; s55 += w55 * f; s56 += w56 * f; s57 += w57 * f; s58 += w58 * f; s59 += w59 * f; s60 += w60 * f; s61 += w61 * f; s62 += w62 * f; s63 += w63 * f; s64 += w64 * f
			end
			local u: vector
			u = s1 + BIG - BIG; lo[1] += (s1 - u) * k * l[1]; hi[1] += u * k * h[1]
			u = s2 + BIG - BIG; lo[2] += (s2 - u) * k * l[2]; hi[2] += u * k * h[2]
			u = s3 + BIG - BIG; lo[3] += (s3 - u) * k * l[3]; hi[3] += u * k * h[3]
			u = s4 + BIG - BIG; lo[4] += (s4 - u) * k * l[4]; hi[4] += u * k * h[4]
			u = s5 + BIG - BIG; lo[5] += (s5 - u) * k * l[5]; hi[5] += u * k * h[5]
			u = s6 + BIG - BIG; lo[6] += (s6 - u) * k * l[6]; hi[6] += u * k * h[6]
			u = s7 + BIG - BIG; lo[7] += (s7 - u) * k * l[7]; hi[7] += u * k * h[7]
			u = s8 + BIG - BIG; lo[8] += (s8 - u) * k * l[8]; hi[8] += u * k * h[8]
			u = s9 + BIG - BIG; lo[9] += (s9 - u) * k * l[9]; hi[9] += u * k * h[9]
			u = s10 + BIG - BIG; lo[10] += (s10 - u) * k * l[10]; hi[10] += u * k * h[10]
			u = s11 + BIG - BIG; lo[11] += (s11 - u) * k * l[11]; hi[11] += u * k * h[11]
			u = s12 + BIG - BIG; lo[12] += (s12 - u) * k * l[12]; hi[12] += u * k * h[12]
			u = s13 + BIG - BIG; lo[13] += (s13 - u) * k * l[13]; hi[13] += u * k * h[13]
			u = s14 + BIG - BIG; lo[14] += (s14 - u) * k * l[14]; hi[14] += u * k * h[14]
			u = s15 + BIG - BIG; lo[15] += (s15 - u) * k * l[15]; hi[15] += u * k * h[15]
			u = s16 + BIG - BIG; lo[16] += (s16 - u) * k * l[16]; hi[16] += u * k * h[16]
			u = s17 + BIG - BIG; lo[17] += (s17 - u) * k * l[17]; hi[17] += u * k * h[17]
			u = s18 + BIG - BIG; lo[18] += (s18 - u) * k * l[18]; hi[18] += u * k * h[18]
			u = s19 + BIG - BIG; lo[19] += (s19 - u) * k * l[19]; hi[19] += u * k * h[19]
			u = s20 + BIG - BIG; lo[20] += (s20 - u) * k * l[20]; hi[20] += u * k * h[20]
			u = s21 + BIG - BIG; lo[21] += (s21 - u) * k * l[21]; hi[21] += u * k * h[21]
			u = s22 + BIG - BIG; lo[22] += (s22 - u) * k * l[22]; hi[22] += u * k * h[22]
			u = s23 + BIG - BIG; lo[23] += (s23 - u) * k * l[23]; hi[23] += u * k * h[23]
			u = s24 + BIG - BIG; lo[24] += (s24 - u) * k * l[24]; hi[24] += u * k * h[24]
			u = s25 + BIG - BIG; lo[25] += (s25 - u) * k * l[25]; hi[25] += u * k * h[25]
			u = s26 + BIG - BIG; lo[26] += (s26 - u) * k * l[26]; hi[26] += u * k * h[26]
			u = s27 + BIG - BIG; lo[27] += (s27 - u) * k * l[27]; hi[27] += u * k * h[27]
			u = s28 + BIG - BIG; lo[28] += (s28 - u) * k * l[28]; hi[28] += u * k * h[28]
			u = s29 + BIG - BIG; lo[29] += (s29 - u) * k * l[29]; hi[29] += u * k * h[29]
			u = s30 + BIG - BIG; lo[30] += (s30 - u) * k * l[30]; hi[30] += u * k * h[30]
			u = s31 + BIG - BIG; lo[31] += (s31 - u) * k * l[31]; hi[31] += u * k * h[31]
			u = s32 + BIG - BIG; lo[32] += (s32 - u) * k * l[32]; hi[32] += u * k * h[32]
			u = s33 + BIG - BIG; lo[33] += (s33 - u) * k * l[33]; hi[33] += u * k * h[33]
			u = s34 + BIG - BIG; lo[34] += (s34 - u) * k * l[34]; hi[34] += u * k * h[34]
			u = s35 + BIG - BIG; lo[35] += (s35 - u) * k * l[35]; hi[35] += u * k * h[35]
			u = s36 + BIG - BIG; lo[36] += (s36 - u) * k * l[36]; hi[36] += u * k * h[36]
			u = s37 + BIG - BIG; lo[37] += (s37 - u) * k * l[37]; hi[37] += u * k * h[37]
			u = s38 + BIG - BIG; lo[38] += (s38 - u) * k * l[38]; hi[38] += u * k * h[38]
			u = s39 + BIG - BIG; lo[39] += (s39 - u) * k * l[39]; hi[39] += u * k * h[39]
			u = s40 + BIG - BIG; lo[40] += (s40 - u) * k * l[40]; hi[40] += u * k * h[40]
			u = s41 + BIG - BIG; lo[41] += (s41 - u) * k * l[41]; hi[41] += u * k * h[41]
			u = s42 + BIG - BIG; lo[42] += (s42 - u) * k * l[42]; hi[42] += u * k * h[42]
			u = s43 + BIG - BIG; lo[43] += (s43 - u) * k * l[43]; hi[43] += u * k * h[43]
			u = s44 + BIG - BIG; lo[44] += (s44 - u) * k * l[44]; hi[44] += u * k * h[44]
			u = s45 + BIG - BIG; lo[45] += (s45 - u) * k * l[45]; hi[45] += u * k * h[45]
			u = s46 + BIG - BIG; lo[46] += (s46 - u) * k * l[46]; hi[46] += u * k * h[46]
			u = s47 + BIG - BIG; lo[47] += (s47 - u) * k * l[47]; hi[47] += u * k * h[47]
			u = s48 + BIG - BIG; lo[48] += (s48 - u) * k * l[48]; hi[48] += u * k * h[48]
			u = s49 + BIG - BIG; lo[49] += (s49 - u) * k * l[49]; hi[49] += u * k * h[49]
			u = s50 + BIG - BIG; lo[50] += (s50 - u) * k * l[50]; hi[50] += u * k * h[50]
			u = s51 + BIG - BIG; lo[51] += (s51 - u) * k * l[51]; hi[51] += u * k * h[51]
			u = s52 + BIG - BIG; lo[52] += (s52 - u) * k * l[52]; hi[52] += u * k * h[52]
			u = s53 + BIG - BIG; lo[53] += (s53 - u) * k * l[53]; hi[53] += u * k * h[53]
			u = s54 + BIG - BIG; lo[54] += (s54 - u) * k * l[54]; hi[54] += u * k * h[54]
			u = s55 + BIG - BIG; lo[55] += (s55 - u) * k * l[55]; hi[55] += u * k * h[55]
			u = s56 + BIG - BIG; lo[56] += (s56 - u) * k * l[56]; hi[56] += u * k * h[56]
			u = s57 + BIG - BIG; lo[57] += (s57 - u) * k * l[57]; hi[57] += u * k * h[57]
			u = s58 + BIG - BIG; lo[58] += (s58 - u) * k * l[58]; hi[58] += u * k * h[58]
			u = s59 + BIG - BIG; lo[59] += (s59 - u) * k * l[59]; hi[59] += u * k * h[59]
			u = s60 + BIG - BIG; lo[60] += (s60 - u) * k * l[60]; hi[60] += u * k * h[60]
			u = s61 + BIG - BIG; lo[61] += (s61 - u) * k * l[61]; hi[61] += u * k * h[61]
			u = s62 + BIG - BIG; lo[62] += (s62 - u) * k * l[62]; hi[62] += u * k * h[62]
			u = s63 + BIG - BIG; lo[63] += (s63 - u) * k * l[63]; hi[63] += u * k * h[63]
			u = s64 + BIG - BIG; lo[64] += (s64 - u) * k * l[64]; hi[64] += u * k * h[64]
			p = last
		end
	end
	return lo, hi
end
-- The full attention of Engine.luau: values V added up by how well their keys K fit q.
function Columns.attend(q: { vector }, K: { { vector } }, V: { { vector } }, out: { vector })
	local exp, unpack, score, top, total = math.exp, table.unpack, table.create(#K // 2, 0), -math.huge, 0
	do
		local q1: vector, q2: vector, q3: vector, q4: vector, q5: vector, q6: vector, q7: vector, q8: vector, q9: vector, q10: vector, q11: vector, q12: vector, q13: vector, q14: vector, q15: vector, q16: vector, q17: vector, q18: vector, q19: vector, q20: vector, q21: vector, q22: vector, q23: vector, q24: vector, q25: vector, q26: vector, q27: vector, q28: vector, q29: vector, q30: vector, q31: vector, q32: vector, q33: vector, q34: vector, q35: vector, q36: vector, q37: vector, q38: vector, q39: vector, q40: vector, q41: vector, q42: vector, q43: vector, q44: vector, q45: vector, q46: vector, q47: vector, q48: vector, q49: vector, q50: vector, q51: vector, q52: vector, q53: vector, q54: vector, q55: vector, q56: vector, q57: vector, q58: vector, q59: vector, q60: vector, q61: vector, q62: vector, q63: vector, q64: vector, q65: vector, q66: vector, q67: vector, q68: vector, q69: vector, q70: vector, q71: vector, q72: vector, q73: vector, q74: vector, q75: vector, q76: vector, q77: vector, q78: vector, q79: vector, q80: vector, q81: vector, q82: vector, q83: vector, q84: vector, q85: vector, q86: vector = unpack(q)
		for t = 1, #K // 2 do
			local w1: vector, w2: vector, w3: vector, w4: vector, w5: vector, w6: vector, w7: vector, w8: vector, w9: vector, w10: vector, w11: vector, w12: vector, w13: vector, w14: vector, w15: vector, w16: vector, w17: vector, w18: vector, w19: vector, w20: vector, w21: vector, w22: vector, w23: vector, w24: vector, w25: vector, w26: vector, w27: vector, w28: vector, w29: vector, w30: vector, w31: vector, w32: vector, w33: vector, w34: vector, w35: vector, w36: vector, w37: vector, w38: vector, w39: vector, w40: vector, w41: vector, w42: vector, w43: vector, w44: vector, w45: vector, w46: vector, w47: vector, w48: vector, w49: vector, w50: vector, w51: vector, w52: vector, w53: vector, w54: vector, w55: vector, w56: vector, w57: vector, w58: vector, w59: vector, w60: vector, w61: vector, w62: vector, w63: vector, w64: vector = unpack(K[t * 2 - 1])
			local w65: vector, w66: vector, w67: vector, w68: vector, w69: vector, w70: vector, w71: vector, w72: vector, w73: vector, w74: vector, w75: vector, w76: vector, w77: vector, w78: vector, w79: vector, w80: vector, w81: vector, w82: vector, w83: vector, w84: vector, w85: vector, w86: vector = unpack(K[t * 2])
			local a: vector = ((((((w1 * q1 + w2 * q2) + (w3 * q3 + (w4 * q4 + w5 * q5))) + ((w6 * q6 + w7 * q7) + (w8 * q8 + (w9 * q9 + w10 * q10)))) + (((w11 * q11 + w12 * q12) + (w13 * q13 + (w14 * q14 + w15 * q15))) + ((w16 * q16 + (w17 * q17 + w18 * q18)) + (w19 * q19 + (w20 * q20 + w21 * q21))))) + ((((w22 * q22 + w23 * q23) + (w24 * q24 + (w25 * q25 + w26 * q26))) + ((w27 * q27 + (w28 * q28 + w29 * q29)) + (w30 * q30 + (w31 * q31 + w32 * q32)))) + (((w33 * q33 + w34 * q34) + (w35 * q35 + (w36 * q36 + w37 * q37))) + ((w38 * q38 + (w39 * q39 + w40 * q40)) + (w41 * q41 + (w42 * q42 + w43 * q43)))))) + (((((w44 * q44 + w45 * q45) + (w46 * q46 + (w47 * q47 + w48 * q48))) + ((w49 * q49 + w50 * q50) + (w51 * q51 + (w52 * q52 + w53 * q53)))) + (((w54 * q54 + w55 * q55) + (w56 * q56 + (w57 * q57 + w58 * q58))) + ((w59 * q59 + (w60 * q60 + w61 * q61)) + (w62 * q62 + (w63 * q63 + w64 * q64))))) + ((((w65 * q65 + w66 * q66) + (w67 * q67 + (w68 * q68 + w69 * q69))) + ((w70 * q70 + (w71 * q71 + w72 * q72)) + (w73 * q73 + (w74 * q74 + w75 * q75)))) + (((w76 * q76 + w77 * q77) + (w78 * q78 + (w79 * q79 + w80 * q80))) + ((w81 * q81 + (w82 * q82 + w83 * q83)) + (w84 * q84 + (w85 * q85 + w86 * q86)))))))
			local s = (a.x + a.y + a.z) / 16
			score[t] = s
			if s > top then top = s end
		end
	end
	for t, s in score do
		local e = exp(s - top)
		score[t] = e
		total += e
	end
	local s1: vector, s2: vector, s3: vector, s4: vector, s5: vector, s6: vector, s7: vector, s8: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s9: vector, s10: vector, s11: vector, s12: vector, s13: vector, s14: vector, s15: vector, s16: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s17: vector, s18: vector, s19: vector, s20: vector, s21: vector, s22: vector, s23: vector, s24: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s25: vector, s26: vector, s27: vector, s28: vector, s29: vector, s30: vector, s31: vector, s32: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s33: vector, s34: vector, s35: vector, s36: vector, s37: vector, s38: vector, s39: vector, s40: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s41: vector, s42: vector, s43: vector, s44: vector, s45: vector, s46: vector, s47: vector, s48: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s49: vector, s50: vector, s51: vector, s52: vector, s53: vector, s54: vector, s55: vector, s56: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s57: vector, s58: vector, s59: vector, s60: vector, s61: vector, s62: vector, s63: vector, s64: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s65: vector, s66: vector, s67: vector, s68: vector, s69: vector, s70: vector, s71: vector, s72: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s73: vector, s74: vector, s75: vector, s76: vector, s77: vector, s78: vector, s79: vector, s80: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	local s81: vector, s82: vector, s83: vector, s84: vector, s85: vector, s86: vector = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
	for t, e in score do
		if e > 1e-6 then
			e /= total
			local w1: vector, w2: vector, w3: vector, w4: vector, w5: vector, w6: vector, w7: vector, w8: vector, w9: vector, w10: vector, w11: vector, w12: vector, w13: vector, w14: vector, w15: vector, w16: vector, w17: vector, w18: vector, w19: vector, w20: vector, w21: vector, w22: vector, w23: vector, w24: vector, w25: vector, w26: vector, w27: vector, w28: vector, w29: vector, w30: vector, w31: vector, w32: vector, w33: vector, w34: vector, w35: vector, w36: vector, w37: vector, w38: vector, w39: vector, w40: vector, w41: vector, w42: vector, w43: vector, w44: vector, w45: vector, w46: vector, w47: vector, w48: vector, w49: vector, w50: vector, w51: vector, w52: vector, w53: vector, w54: vector, w55: vector, w56: vector, w57: vector, w58: vector, w59: vector, w60: vector, w61: vector, w62: vector, w63: vector, w64: vector = unpack(V[t * 2 - 1])
			local w65: vector, w66: vector, w67: vector, w68: vector, w69: vector, w70: vector, w71: vector, w72: vector, w73: vector, w74: vector, w75: vector, w76: vector, w77: vector, w78: vector, w79: vector, w80: vector, w81: vector, w82: vector, w83: vector, w84: vector, w85: vector, w86: vector = unpack(V[t * 2])
			s1 += w1 * e; s2 += w2 * e; s3 += w3 * e; s4 += w4 * e; s5 += w5 * e; s6 += w6 * e; s7 += w7 * e; s8 += w8 * e
			s9 += w9 * e; s10 += w10 * e; s11 += w11 * e; s12 += w12 * e; s13 += w13 * e; s14 += w14 * e; s15 += w15 * e; s16 += w16 * e
			s17 += w17 * e; s18 += w18 * e; s19 += w19 * e; s20 += w20 * e; s21 += w21 * e; s22 += w22 * e; s23 += w23 * e; s24 += w24 * e
			s25 += w25 * e; s26 += w26 * e; s27 += w27 * e; s28 += w28 * e; s29 += w29 * e; s30 += w30 * e; s31 += w31 * e; s32 += w32 * e
			s33 += w33 * e; s34 += w34 * e; s35 += w35 * e; s36 += w36 * e; s37 += w37 * e; s38 += w38 * e; s39 += w39 * e; s40 += w40 * e
			s41 += w41 * e; s42 += w42 * e; s43 += w43 * e; s44 += w44 * e; s45 += w45 * e; s46 += w46 * e; s47 += w47 * e; s48 += w48 * e
			s49 += w49 * e; s50 += w50 * e; s51 += w51 * e; s52 += w52 * e; s53 += w53 * e; s54 += w54 * e; s55 += w55 * e; s56 += w56 * e
			s57 += w57 * e; s58 += w58 * e; s59 += w59 * e; s60 += w60 * e; s61 += w61 * e; s62 += w62 * e; s63 += w63 * e; s64 += w64 * e
			s65 += w65 * e; s66 += w66 * e; s67 += w67 * e; s68 += w68 * e; s69 += w69 * e; s70 += w70 * e; s71 += w71 * e; s72 += w72 * e
			s73 += w73 * e; s74 += w74 * e; s75 += w75 * e; s76 += w76 * e; s77 += w77 * e; s78 += w78 * e; s79 += w79 * e; s80 += w80 * e
			s81 += w81 * e; s82 += w82 * e; s83 += w83 * e; s84 += w84 * e; s85 += w85 * e; s86 += w86 * e
		end
	end
	out[1] = s1; out[2] = s2; out[3] = s3; out[4] = s4; out[5] = s5; out[6] = s6; out[7] = s7; out[8] = s8
	out[9] = s9; out[10] = s10; out[11] = s11; out[12] = s12; out[13] = s13; out[14] = s14; out[15] = s15; out[16] = s16
	out[17] = s17; out[18] = s18; out[19] = s19; out[20] = s20; out[21] = s21; out[22] = s22; out[23] = s23; out[24] = s24
	out[25] = s25; out[26] = s26; out[27] = s27; out[28] = s28; out[29] = s29; out[30] = s30; out[31] = s31; out[32] = s32
	out[33] = s33; out[34] = s34; out[35] = s35; out[36] = s36; out[37] = s37; out[38] = s38; out[39] = s39; out[40] = s40
	out[41] = s41; out[42] = s42; out[43] = s43; out[44] = s44; out[45] = s45; out[46] = s46; out[47] = s47; out[48] = s48
	out[49] = s49; out[50] = s50; out[51] = s51; out[52] = s52; out[53] = s53; out[54] = s54; out[55] = s55; out[56] = s56
	out[57] = s57; out[58] = s58; out[59] = s59; out[60] = s60; out[61] = s61; out[62] = s62; out[63] = s63; out[64] = s64
	out[65] = s65; out[66] = s66; out[67] = s67; out[68] = s68; out[69] = s69; out[70] = s70; out[71] = s71; out[72] = s72
	out[73] = s73; out[74] = s74; out[75] = s75; out[76] = s76; out[77] = s77; out[78] = s78; out[79] = s79; out[80] = s80
	out[81] = s81; out[82] = s82; out[83] = s83; out[84] = s84; out[85] = s85; out[86] = s86
end

-- m * x for rows lo*12 .. hi*12-1 into dst (f32), where byte `at` is row 0.
function Columns.mul(m: Matrix, picks: Picks, dst: buffer, at: number)
	local k, d, last = picks.k, at + m.lo * 48, at + m.hi * 48
	local function write(lo: { vector }, hi: { vector }) -- they take turns: three rows from the first, three from the second
		for v, a: vector in lo do
			if d >= last then break end -- the word list is made up to whole tables
			local b: vector = hi[v]
			buffer.writef32(dst, d, a.x); buffer.writef32(dst, d + 4, a.y); buffer.writef32(dst, d + 8, a.z)
			buffer.writef32(dst, d + 12, b.x); buffer.writef32(dst, d + 16, b.y); buffer.writef32(dst, d + 20, b.z)
			d += 24
		end
	end
	if m.tiles then
		local lo, hi = table.clone(m.none), table.clone(m.none)
		for pair, column in m.tiles do layer(column, m.scales[pair], picks.all, pair * 64 - 64, k[pair * 2 - 1], k[pair * 2], lo, hi) end
		write(lo, hi)
	else
		Columns.pick(picks.all, k, picks, 0)
		for n, w in m.words do write(part(w, m.low[n], m.high[n], picks, 8)) end
	end
end

-- Reads one row of the word list back out (a word-piece's vector). The row must be in lo..hi.
function Columns.row(m: Matrix, row: number, dst: buffer)
	local v, lane, upper = row // 6 - m.lo * 2, row % 3, row % 6 >= 3
	local n, r = v // 64 + 1, v % 64 + 1
	local scales = if upper then m.high[n] else m.low[n]
	local function pick(a: vector): number return if lane == 0 then a.x elseif lane == 1 then a.y else a.z end
	for c, col in m.words[n] do
		local s: vector = col[r]
		local u: vector = s + BIG - BIG
		buffer.writef32(dst, c * 4 - 4, pick(if upper then u else s - u) * pick(scales[(c - 1) // 32 + 1][r]))
	end
end
return Columns
