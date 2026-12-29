--!strict
--!optimize 2
-- Written by tools/columns.py. Matrix x vector for servers without machine code, where every instruction costs
-- the same few nanoseconds whatever it does. So each one has to do as much as it can: a vector holds six
-- weights (three lanes, two whole numbers in each: low + 32768 * high) and a multiply works on all six.
-- Weights are kept in small tables, 12 rows of 64 columns each with their scales behind them, and read from front to
-- back: a live server's memory is slow, and 64 lists side by side are more than a processor reads ahead for
-- (measured there on 2026-12-28: 3.6 ns a weight side by side, 2.65 in small tables). Only the word list is kept
-- column by column, because its first look leaves out half of the columns.
-- At most 8 columns are summed at a time: 31 * 63 * 8 stays below half of 32768, so the low number can be told
-- from the high one. A lane keeps 24 bits, so the low number loses a little to rounding. Short sums, a small
-- distance and adding in pairs keep that down (tools/rounding.py: what it does to the answers).
local Columns = {}
local L = 32768
local B = 1.5 * 2 ^ 23 * L
local BIG = vector.create(B, B, B) -- adding and taking it away leaves whole multiples of L
local ZERO = vector.zero
local floor, abs = math.floor, math.abs

-- tiles[pair of groups][block]: 64 columns of the first six rows, 64 of the other six, then their eight scales
export type Matrix = { rows: number, cols: number, lo: number, hi: number, n: number, tiles: { { { vector } } }?, w: { { vector } }, low: { { vector } }, high: { { vector } }, none: { vector } }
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
	local n, cols, groups = m.n, t.cols, t.cols // 32
	local w, low, high = table.create(cols), table.create(groups), table.create(groups)
	for c = 1, cols do w[c] = table.create(n, ZERO) end
	for g = 1, groups do low[g], high[g] = table.create(n, ZERO), table.create(n, ZERO) end
	local T = TRIPLE
	source.raw(t, lo, hi, function(block: number, count: number, b: buffer, o: number, step: number)
		local first, last = (block - lo) * 2 + 1, (block - lo + count) * 2
		for c, col in w do
			local at = o + (c - 1) * 9
			for v = first, last, 2 do -- 72 bits: four times three weights of 6 bits
				local x, y = buffer.readu32(b, at), buffer.readu32(b, at + 4)
				col[v] = T[x % 262144 + 1] + T[x // 262144 + y % 16 * 16384 + 1] * L
				col[v + 1] = T[y // 16 % 262144 + 1] + T[y // 4194304 + buffer.readu8(b, at + 8) * 1024 + 1] * L
				at += step
			end
		end
	end, function(block: number, b: buffer, o: number)
		for g = 1, groups do
			for v = 1, 2 do
				low[g][(block - lo) * 2 + v], high[g][(block - lo) * 2 + v] = unit(b, o, t.unit), unit(b, o + 6, t.unit / L)
				o += 12
			end
		end
	end)
	m.w, m.low, m.high = w, low, high
end
local function byTile(source: any, t: any, lo: number, hi: number, m: any)
	local tiles, T = table.create(t.cols // 64), TRIPLE
	for pair = 1, t.cols // 64 do tiles[pair] = table.create(hi - lo) end
	source.raw(t, lo, hi, function(block: number, count: number, b: buffer, o: number, step: number)
		for i = 0, count - 1 do
			local at = o + i * step
			for _, column in tiles do
				local tile = table.create(136, ZERO)
				for c = 1, 64 do
					local x, y = buffer.readu32(b, at), buffer.readu32(b, at + 4)
					tile[c] = T[x % 262144 + 1] + T[x // 262144 + y % 16 * 16384 + 1] * L
					tile[c + 64] = T[y // 16 % 262144 + 1] + T[y // 4194304 + buffer.readu8(b, at + 8) * 1024 + 1] * L
					at += 9
				end
				column[block - lo + i + 1] = tile
			end
		end
	end, function(block: number, b: buffer, o: number)
		for _, column in tiles do
			local tile = column[block - lo + 1]
			for g = 0, 1 do -- 129 to 132: low and high of the first group, then of the second; 133 to 136: the other six rows
				tile[129 + g * 2], tile[130 + g * 2] = unit(b, o, t.unit), unit(b, o + 6, t.unit / L)
				tile[133 + g * 2], tile[134 + g * 2] = unit(b, o + 12, t.unit), unit(b, o + 18, t.unit / L)
				o += 24
			end
		end
	end)
	m.tiles = tiles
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
-- For the word list: only the columns with more than `skip`, made up to a multiple of four.
function Columns.pick(all: { number }, k: { number }, p: Picks, skip: number)
	local at, col, val = 0, p.col, p.x
	p.k = k
	for g = 1, #k do
		local many = 0
		local c = g * 32 - 32
		for i = c + 1, c + 32 do
			local v = all[i]
			if v > skip or v < -skip then at += 1; many += 1; col[at] = i; val[at] = v end
		end
		while many % 4 ~= 0 do at += 1; many += 1; col[at] = c + 1; val[at] = 0 end
		p.count[g] = many
	end
end
-- The best rows of m * x, for choosing the next word-piece: a rough look at all rows with the larger inputs only,
-- then the exact sums of the most promising. It held the true first choice 369 times out of 369 (tools/shortcuts.py).
local ROUGH, FEW = 18, 64
function Columns.best(m: Matrix, x: buffer, exact: Picks, rough: Picks, from: number, to: number): { { number } }
	Columns.round(x, m.cols, exact)
	Columns.pick(exact.all, exact.k, exact, 0); Columns.pick(exact.all, exact.k, rough, ROUGH)
	local lo, hi = Columns.sum(m, rough)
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
	local w, col, val, out = m.w, exact.col, exact.x, {}
	for _, row in ids do
		local v, lane, upper = row // 6 - m.lo * 2 + 1, row % 3, row % 6 >= 3
		local scales, sum: vector, p = if upper then m.high else m.low, ZERO, 0
		for g, many in exact.count do
			if g > #scales then break end
			local group: vector = ZERO
			for run = p + 1, p + many, 8 do
				local s: vector = ZERO
				for i = run, math.min(run + 7, p + many) do s += w[col[i]][v] * val[i] end
				local u: vector = s + BIG - BIG
				group += if upper then u else s - u
			end
			sum += group * exact.k[g] * scales[g][v]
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

type Loop = (w: { { vector } }, col: { number }, x: { number }, p: number, k: number, low: { vector }, high: { vector }, lo: { vector }, hi: { vector }) -> ()
local LOOPS: { Loop } = {}
local layer: any -- 64 columns of all tiles
LOOPS[1] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]]
	local x1, x2, x3, x4 = x[p + 1], x[p + 2], x[p + 3], x[p + 4]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = ((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4))
		local u1: vector = s1 + BIG - BIG
		lo[r] += (s1 - u1) * k * scale
		hi[r] += u1 * k * high[r]
	end
end
LOOPS[2] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		lo[r] += (s1 - u1) * k * scale
		hi[r] += u1 * k * high[r]
	end
end
LOOPS[3] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]]
	local x9, x10, x11, x12 = x[p + 9], x[p + 10], x[p + 11], x[p + 12]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = ((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12))
		local u2: vector = s2 + BIG - BIG
		lo[r] += ((s1 - u1) + (s2 - u2)) * k * scale
		hi[r] += (u1 + u2) * k * high[r]
	end
end
LOOPS[4] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector }, c13: { vector }, c14: { vector }, c15: { vector }, c16: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]], w[col[p + 13]], w[col[p + 14]], w[col[p + 15]], w[col[p + 16]]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12)) + ((c13[r] * x13 + c14[r] * x14) + (c15[r] * x15 + c16[r] * x16)))
		local u2: vector = s2 + BIG - BIG
		lo[r] += ((s1 - u1) + (s2 - u2)) * k * scale
		hi[r] += (u1 + u2) * k * high[r]
	end
end
LOOPS[5] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector }, c13: { vector }, c14: { vector }, c15: { vector }, c16: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]], w[col[p + 13]], w[col[p + 14]], w[col[p + 15]], w[col[p + 16]]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local c17: { vector }, c18: { vector }, c19: { vector }, c20: { vector } = w[col[p + 17]], w[col[p + 18]], w[col[p + 19]], w[col[p + 20]]
	local x17, x18, x19, x20 = x[p + 17], x[p + 18], x[p + 19], x[p + 20]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12)) + ((c13[r] * x13 + c14[r] * x14) + (c15[r] * x15 + c16[r] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = ((c17[r] * x17 + c18[r] * x18) + (c19[r] * x19 + c20[r] * x20))
		local u3: vector = s3 + BIG - BIG
		lo[r] += ((s1 - u1) + ((s2 - u2) + (s3 - u3))) * k * scale
		hi[r] += (u1 + (u2 + u3)) * k * high[r]
	end
end
LOOPS[6] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector }, c13: { vector }, c14: { vector }, c15: { vector }, c16: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]], w[col[p + 13]], w[col[p + 14]], w[col[p + 15]], w[col[p + 16]]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local c17: { vector }, c18: { vector }, c19: { vector }, c20: { vector }, c21: { vector }, c22: { vector }, c23: { vector }, c24: { vector } = w[col[p + 17]], w[col[p + 18]], w[col[p + 19]], w[col[p + 20]], w[col[p + 21]], w[col[p + 22]], w[col[p + 23]], w[col[p + 24]]
	local x17, x18, x19, x20, x21, x22, x23, x24 = x[p + 17], x[p + 18], x[p + 19], x[p + 20], x[p + 21], x[p + 22], x[p + 23], x[p + 24]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12)) + ((c13[r] * x13 + c14[r] * x14) + (c15[r] * x15 + c16[r] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = (((c17[r] * x17 + c18[r] * x18) + (c19[r] * x19 + c20[r] * x20)) + ((c21[r] * x21 + c22[r] * x22) + (c23[r] * x23 + c24[r] * x24)))
		local u3: vector = s3 + BIG - BIG
		lo[r] += ((s1 - u1) + ((s2 - u2) + (s3 - u3))) * k * scale
		hi[r] += (u1 + (u2 + u3)) * k * high[r]
	end
end
LOOPS[7] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector }, c13: { vector }, c14: { vector }, c15: { vector }, c16: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]], w[col[p + 13]], w[col[p + 14]], w[col[p + 15]], w[col[p + 16]]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local c17: { vector }, c18: { vector }, c19: { vector }, c20: { vector }, c21: { vector }, c22: { vector }, c23: { vector }, c24: { vector } = w[col[p + 17]], w[col[p + 18]], w[col[p + 19]], w[col[p + 20]], w[col[p + 21]], w[col[p + 22]], w[col[p + 23]], w[col[p + 24]]
	local x17, x18, x19, x20, x21, x22, x23, x24 = x[p + 17], x[p + 18], x[p + 19], x[p + 20], x[p + 21], x[p + 22], x[p + 23], x[p + 24]
	local c25: { vector }, c26: { vector }, c27: { vector }, c28: { vector } = w[col[p + 25]], w[col[p + 26]], w[col[p + 27]], w[col[p + 28]]
	local x25, x26, x27, x28 = x[p + 25], x[p + 26], x[p + 27], x[p + 28]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12)) + ((c13[r] * x13 + c14[r] * x14) + (c15[r] * x15 + c16[r] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = (((c17[r] * x17 + c18[r] * x18) + (c19[r] * x19 + c20[r] * x20)) + ((c21[r] * x21 + c22[r] * x22) + (c23[r] * x23 + c24[r] * x24)))
		local u3: vector = s3 + BIG - BIG
		local s4: vector = ((c25[r] * x25 + c26[r] * x26) + (c27[r] * x27 + c28[r] * x28))
		local u4: vector = s4 + BIG - BIG
		lo[r] += (((s1 - u1) + (s2 - u2)) + ((s3 - u3) + (s4 - u4))) * k * scale
		hi[r] += ((u1 + u2) + (u3 + u4)) * k * high[r]
	end
end
LOOPS[8] = function(w, col, x, p, k, low, high, lo, hi)
	local c1: { vector }, c2: { vector }, c3: { vector }, c4: { vector }, c5: { vector }, c6: { vector }, c7: { vector }, c8: { vector } = w[col[p + 1]], w[col[p + 2]], w[col[p + 3]], w[col[p + 4]], w[col[p + 5]], w[col[p + 6]], w[col[p + 7]], w[col[p + 8]]
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local c9: { vector }, c10: { vector }, c11: { vector }, c12: { vector }, c13: { vector }, c14: { vector }, c15: { vector }, c16: { vector } = w[col[p + 9]], w[col[p + 10]], w[col[p + 11]], w[col[p + 12]], w[col[p + 13]], w[col[p + 14]], w[col[p + 15]], w[col[p + 16]]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local c17: { vector }, c18: { vector }, c19: { vector }, c20: { vector }, c21: { vector }, c22: { vector }, c23: { vector }, c24: { vector } = w[col[p + 17]], w[col[p + 18]], w[col[p + 19]], w[col[p + 20]], w[col[p + 21]], w[col[p + 22]], w[col[p + 23]], w[col[p + 24]]
	local x17, x18, x19, x20, x21, x22, x23, x24 = x[p + 17], x[p + 18], x[p + 19], x[p + 20], x[p + 21], x[p + 22], x[p + 23], x[p + 24]
	local c25: { vector }, c26: { vector }, c27: { vector }, c28: { vector }, c29: { vector }, c30: { vector }, c31: { vector }, c32: { vector } = w[col[p + 25]], w[col[p + 26]], w[col[p + 27]], w[col[p + 28]], w[col[p + 29]], w[col[p + 30]], w[col[p + 31]], w[col[p + 32]]
	local x25, x26, x27, x28, x29, x30, x31, x32 = x[p + 25], x[p + 26], x[p + 27], x[p + 28], x[p + 29], x[p + 30], x[p + 31], x[p + 32]
	local BIG: vector = BIG
	for r, scale: vector in low do
		local s1: vector = (((c1[r] * x1 + c2[r] * x2) + (c3[r] * x3 + c4[r] * x4)) + ((c5[r] * x5 + c6[r] * x6) + (c7[r] * x7 + c8[r] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((c9[r] * x9 + c10[r] * x10) + (c11[r] * x11 + c12[r] * x12)) + ((c13[r] * x13 + c14[r] * x14) + (c15[r] * x15 + c16[r] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = (((c17[r] * x17 + c18[r] * x18) + (c19[r] * x19 + c20[r] * x20)) + ((c21[r] * x21 + c22[r] * x22) + (c23[r] * x23 + c24[r] * x24)))
		local u3: vector = s3 + BIG - BIG
		local s4: vector = (((c25[r] * x25 + c26[r] * x26) + (c27[r] * x27 + c28[r] * x28)) + ((c29[r] * x29 + c30[r] * x30) + (c31[r] * x31 + c32[r] * x32)))
		local u4: vector = s4 + BIG - BIG
		lo[r] += (((s1 - u1) + (s2 - u2)) + ((s3 - u3) + (s4 - u4))) * k * scale
		hi[r] += ((u1 + u2) + (u3 + u4)) * k * high[r]
	end
end
layer = function(tiles: { { vector } }, x: { number }, p: number, k: number, k2: number, lo: { vector }, hi: { vector })
	local x1, x2, x3, x4, x5, x6, x7, x8 = x[p + 1], x[p + 2], x[p + 3], x[p + 4], x[p + 5], x[p + 6], x[p + 7], x[p + 8]
	local x9, x10, x11, x12, x13, x14, x15, x16 = x[p + 9], x[p + 10], x[p + 11], x[p + 12], x[p + 13], x[p + 14], x[p + 15], x[p + 16]
	local x17, x18, x19, x20, x21, x22, x23, x24 = x[p + 17], x[p + 18], x[p + 19], x[p + 20], x[p + 21], x[p + 22], x[p + 23], x[p + 24]
	local x25, x26, x27, x28, x29, x30, x31, x32 = x[p + 25], x[p + 26], x[p + 27], x[p + 28], x[p + 29], x[p + 30], x[p + 31], x[p + 32]
	local x33, x34, x35, x36, x37, x38, x39, x40 = x[p + 33], x[p + 34], x[p + 35], x[p + 36], x[p + 37], x[p + 38], x[p + 39], x[p + 40]
	local x41, x42, x43, x44, x45, x46, x47, x48 = x[p + 41], x[p + 42], x[p + 43], x[p + 44], x[p + 45], x[p + 46], x[p + 47], x[p + 48]
	local x49, x50, x51, x52, x53, x54, x55, x56 = x[p + 49], x[p + 50], x[p + 51], x[p + 52], x[p + 53], x[p + 54], x[p + 55], x[p + 56]
	local x57, x58, x59, x60, x61, x62, x63, x64 = x[p + 57], x[p + 58], x[p + 59], x[p + 60], x[p + 61], x[p + 62], x[p + 63], x[p + 64]
	local BIG: vector = BIG
	local r = 1
	for _, t: { vector } in tiles do
		do
		local s1: vector = (((t[1] * x1 + t[2] * x2) + (t[3] * x3 + t[4] * x4)) + ((t[5] * x5 + t[6] * x6) + (t[7] * x7 + t[8] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((t[9] * x9 + t[10] * x10) + (t[11] * x11 + t[12] * x12)) + ((t[13] * x13 + t[14] * x14) + (t[15] * x15 + t[16] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = (((t[17] * x17 + t[18] * x18) + (t[19] * x19 + t[20] * x20)) + ((t[21] * x21 + t[22] * x22) + (t[23] * x23 + t[24] * x24)))
		local u3: vector = s3 + BIG - BIG
		local s4: vector = (((t[25] * x25 + t[26] * x26) + (t[27] * x27 + t[28] * x28)) + ((t[29] * x29 + t[30] * x30) + (t[31] * x31 + t[32] * x32)))
		local u4: vector = s4 + BIG - BIG
		local s5: vector = (((t[33] * x33 + t[34] * x34) + (t[35] * x35 + t[36] * x36)) + ((t[37] * x37 + t[38] * x38) + (t[39] * x39 + t[40] * x40)))
		local u5: vector = s5 + BIG - BIG
		local s6: vector = (((t[41] * x41 + t[42] * x42) + (t[43] * x43 + t[44] * x44)) + ((t[45] * x45 + t[46] * x46) + (t[47] * x47 + t[48] * x48)))
		local u6: vector = s6 + BIG - BIG
		local s7: vector = (((t[49] * x49 + t[50] * x50) + (t[51] * x51 + t[52] * x52)) + ((t[53] * x53 + t[54] * x54) + (t[55] * x55 + t[56] * x56)))
		local u7: vector = s7 + BIG - BIG
		local s8: vector = (((t[57] * x57 + t[58] * x58) + (t[59] * x59 + t[60] * x60)) + ((t[61] * x61 + t[62] * x62) + (t[63] * x63 + t[64] * x64)))
		local u8: vector = s8 + BIG - BIG
		lo[r] += (((s1 - u1) + (s2 - u2)) + ((s3 - u3) + (s4 - u4))) * k * t[129] + (((s5 - u5) + (s6 - u6)) + ((s7 - u7) + (s8 - u8))) * k2 * t[131]
		hi[r] += ((u1 + u2) + (u3 + u4)) * k * t[130] + ((u5 + u6) + (u7 + u8)) * k2 * t[132]
		end
		do
		local s1: vector = (((t[65] * x1 + t[66] * x2) + (t[67] * x3 + t[68] * x4)) + ((t[69] * x5 + t[70] * x6) + (t[71] * x7 + t[72] * x8)))
		local u1: vector = s1 + BIG - BIG
		local s2: vector = (((t[73] * x9 + t[74] * x10) + (t[75] * x11 + t[76] * x12)) + ((t[77] * x13 + t[78] * x14) + (t[79] * x15 + t[80] * x16)))
		local u2: vector = s2 + BIG - BIG
		local s3: vector = (((t[81] * x17 + t[82] * x18) + (t[83] * x19 + t[84] * x20)) + ((t[85] * x21 + t[86] * x22) + (t[87] * x23 + t[88] * x24)))
		local u3: vector = s3 + BIG - BIG
		local s4: vector = (((t[89] * x25 + t[90] * x26) + (t[91] * x27 + t[92] * x28)) + ((t[93] * x29 + t[94] * x30) + (t[95] * x31 + t[96] * x32)))
		local u4: vector = s4 + BIG - BIG
		local s5: vector = (((t[97] * x33 + t[98] * x34) + (t[99] * x35 + t[100] * x36)) + ((t[101] * x37 + t[102] * x38) + (t[103] * x39 + t[104] * x40)))
		local u5: vector = s5 + BIG - BIG
		local s6: vector = (((t[105] * x41 + t[106] * x42) + (t[107] * x43 + t[108] * x44)) + ((t[109] * x45 + t[110] * x46) + (t[111] * x47 + t[112] * x48)))
		local u6: vector = s6 + BIG - BIG
		local s7: vector = (((t[113] * x49 + t[114] * x50) + (t[115] * x51 + t[116] * x52)) + ((t[117] * x53 + t[118] * x54) + (t[119] * x55 + t[120] * x56)))
		local u7: vector = s7 + BIG - BIG
		local s8: vector = (((t[121] * x57 + t[122] * x58) + (t[123] * x59 + t[124] * x60)) + ((t[125] * x61 + t[126] * x62) + (t[127] * x63 + t[128] * x64)))
		local u8: vector = s8 + BIG - BIG
		lo[r + 1] += (((s1 - u1) + (s2 - u2)) + ((s3 - u3) + (s4 - u4))) * k * t[133] + (((s5 - u5) + (s6 - u6)) + ((s7 - u7) + (s8 - u8))) * k2 * t[135]
		hi[r + 1] += ((u1 + u2) + (u3 + u4)) * k * t[134] + ((u5 + u6) + (u7 + u8)) * k2 * t[136]
		end
		r += 2
	end
end

-- m * x for rows lo*12 .. hi*12-1: two lists that take turns, three rows from the first, three from the second.
function Columns.sum(m: Matrix, picks: Picks): ({ vector }, { vector })
	local lo, hi, k = table.clone(m.none), table.clone(m.none), picks.k
	if m.tiles then
		for pair, column in m.tiles do layer(column, picks.all, pair * 64 - 64, k[pair * 2 - 1], k[pair * 2], lo, hi) end
		return lo, hi
	end
	local p = 0
	for g = 1, m.cols // 32 do
		local many = picks.count[g]
		if many > 0 then LOOPS[many // 4](m.w, picks.col, picks.x, p, k[g], m.low[g], m.high[g], lo, hi); p += many end
	end
	return lo, hi
end
-- The same into dst (f32), where byte `at` is row 0.
function Columns.mul(m: Matrix, picks: Picks, dst: buffer, at: number)
	if not m.tiles then Columns.pick(picks.all, picks.k, picks, 0) end
	local lo, hi = Columns.sum(m, picks)
	local d = at + m.lo * 48
	for v, a: vector in lo do
		local b: vector = hi[v]
		buffer.writef32(dst, d, a.x); buffer.writef32(dst, d + 4, a.y); buffer.writef32(dst, d + 8, a.z)
		buffer.writef32(dst, d + 12, b.x); buffer.writef32(dst, d + 16, b.y); buffer.writef32(dst, d + 20, b.z)
		d += 24
	end
end

-- Reads one row of the word list back out (a word-piece's vector). The row must be in lo..hi.
function Columns.row(m: Matrix, row: number, dst: buffer)
	local v, lane, upper = row // 6 - m.lo * 2 + 1, row % 3, row % 6 >= 3
	local scales = if upper then m.high else m.low
	local function pick(a: vector): number return if lane == 0 then a.x elseif lane == 1 then a.y else a.z end
	for c, col in m.w do
		local s: vector = col[v]
		local u: vector = s + BIG - BIG
		buffer.writef32(dst, c * 4 - 4, pick(if upper then u else s - u) * pick(scales[(c - 1) // 32 + 1][v]))
	end
end
return Columns
