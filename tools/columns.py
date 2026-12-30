"""Writes src/server/Model/Columns.luau: the loops that multiply, written out because the interpreter pays for each
step of a loop."""
import os
RUN, L = 8, 32768 # columns summed at a time, and how far apart the two numbers are
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = '''--!strict
--!optimize 2
-- Written by tools/columns.py. Matrix x vector for servers without machine code, where every instruction costs
-- the same few nanoseconds whatever it does. So each one has to do as much as it can: a vector holds six
-- weights (three lanes, two whole numbers in each: low + LLL * high) and a multiply works on all six.
-- Weights are kept in small tables, 6 rows of 64 columns each, and read from front to back: a live server's memory is slow, and 64 lists side by side are more than a processor reads ahead for
-- (measured there on 2026-12-28: 3.6 ns a weight side by side, 2.65 in small tables). table.unpack puts a whole
-- table into local variables at once, which costs about half of reading its 64 vectors one by one. The word list is
-- kept the other way round, 64 vectors of one column in a table, because its first look leaves out most columns.
-- 64 vectors are 1024 bytes, the most that Luau packs tightly: Roblox gives anything larger 4096 (measured 2026-12-29). With
-- the four scales in the same table the model needed 3 GB more and could not start.
-- At most RRR columns are summed at a time: 31 * 63 * RRR stays below half of LLL, so the low number can be told
-- from the high one. A lane keeps 24 bits, so the low number loses a little to rounding. Short sums, a small
-- distance and adding in pairs keep that down (tools/rounding.py: what it does to the answers).
-- Adding BIG and taking it away again leaves the high numbers. The four sums of a group are added to one BIG in
-- turn, so that it is added once and not four times.
local Columns = {}
local L = LLL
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
			for run = p + 1, p + many, RRR do
				local s: vector = ZERO
				for i = run, math.min(run + RRR - 1, p + many) do s += w[col[i]][r] * val[i] end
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
'''
TAIL = '''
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
		for n, w in m.words do write(part(w, m.low[n], m.high[n], picks, RRR)) end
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
'''
def pairs(l): # a + b + c + d as (a + b) + (c + d): as many additions, less rounding
    return l[0] if len(l) == 1 else f"({pairs(l[:len(l) // 2])} + {pairs(l[len(l) // 2:])})"
def names(a, n, more=""): return ", ".join(f"{a}{j}{more}" for j in range(1, n + 1))
a = ["layer = function(tiles: { { vector } }, scales: { { vector } }, x: { number }, p: number, k: number, k2: number, lo: { vector }, hi: { vector })"]
for i in range(1, 65, 8):
    a.append("\tlocal " + ", ".join(f"x{j}" for j in range(i, i + 8)) + " = " + ", ".join(f"x[p + {j}]" for j in range(i, i + 8)))
a += ["\tlocal BIG: vector, unpack = BIG, table.unpack", "\tlocal l1, u1, l2, u2 = scales[1], scales[2], scales[3], scales[4]", "\tfor r, t in tiles do", f"\t\tlocal {names('w', 64, ': vector')} = unpack(t)"]
lo, hi = [], []
for g, k, low in ((0, "k", 1), (4, "k2", 2)): # s1 to s4 are the sums of the first group, h1 to h4 their high numbers so far
    before = "BIG"
    for v in range(g + 1, g + 5):
        a.append(f"\t\tlocal s{v}: vector = " + pairs([f"w{j} * x{j}" for j in range(v * RUN - RUN + 1, v * RUN + 1)]))
        a.append(f"\t\tlocal h{v}: vector = {before} + s{v}")
        before = f"h{v}"
    lo.append(f"(((s{g + 1} + s{g + 2}) - (h{g + 2} - BIG)) + ((s{g + 3} + s{g + 4}) - (h{g + 4} - h{g + 2}))) * {k} * l{low}[r]")
    hi.append(f"(h{g + 4} - BIG) * {k} * u{low}[r]")
a += ["\t\tlo[r] += " + " + ".join(lo), "\t\thi[r] += " + " + ".join(hi), "\tend", "end"]
a += ["-- `run`: how many columns are summed before the low and the high numbers are told apart.",
      "part = function(w: { { vector } }, low: { { vector } }, high: { { vector } }, picks: Picks, run: number): ({ vector }, { vector })",
      "\tlocal BIG: vector, unpack, col, x, p = BIG, table.unpack, picks.col, picks.x, 0",
      "\tlocal lo, hi = table.create(64, ZERO), table.create(64, ZERO)",
      "\tfor g, l in low do", "\t\tlocal h, k, stop = high[g], picks.k[g], p + picks.count[g]", "\t\twhile p < stop do",
      "\t\t\tlocal last, f = math.min(p + run, stop), x[p + 1]",
      f"\t\t\tlocal {names('s', 64, ': vector')}", "\t\t\tdo", f"\t\t\t\tlocal {names('w', 64, ': vector')} = unpack(w[col[p + 1]])",
      "\t\t\t\t" + "; ".join(f"s{j} = w{j} * f" for j in range(1, 65)), "\t\t\tend"]
a += ["\t\t\tfor i = p + 2, last do", "\t\t\t\tf = x[i]", f"\t\t\t\tlocal {names('w', 64, ': vector')} = unpack(w[col[i]])",
      "\t\t\t\t" + "; ".join(f"s{j} += w{j} * f" for j in range(1, 65)), "\t\t\tend", "\t\t\tlocal u: vector"]
for j in range(1, 65): a.append(f"\t\t\tu = s{j} + BIG - BIG; lo[{j}] += (s{j} - u) * k * l[{j}]; hi[{j}] += u * k * h[{j}]")
a += ["\t\t\tp = last", "\t\tend", "\tend", "\treturn lo, hi", "end"]
many = 86 # vectors in a key or a value: 256 numbers, the last one padded
def lines(l, by=8, tab="\t\t"): return [tab + "; ".join(l[i:i + by]) for i in range(0, len(l), by)]
a += ["-- The full attention of Engine.luau: values V added up by how well their keys K fit q.",
      "function Columns.attend(q: { vector }, K: { { vector } }, V: { { vector } }, out: { vector })",
      "\tlocal exp, unpack, score, top, total = math.exp, table.unpack, table.create(#K // 2, 0), -math.huge, 0", "\tdo",
      f"\t\tlocal {names('q', many, ': vector')} = unpack(q)", "\t\tfor t = 1, #K // 2 do",
      f"\t\t\tlocal {names('w', 64, ': vector')} = unpack(K[t * 2 - 1])", f"\t\t\tlocal {', '.join(f'w{j}: vector' for j in range(65, many + 1))} = unpack(K[t * 2])",
      "\t\t\tlocal a: vector = " + pairs([f"w{j} * q{j}" for j in range(1, many + 1)]),
      "\t\t\tlocal s = (a.x + a.y + a.z) / 16", "\t\t\tscore[t] = s", "\t\t\tif s > top then top = s end", "\t\tend", "\tend",
      "\tfor t, s in score do", "\t\tlocal e = exp(s - top)", "\t\tscore[t] = e", "\t\ttotal += e", "\tend"]
for i in range(1, many + 1, 8): a.append("\tlocal " + ", ".join(f"s{j}: vector" for j in range(i, min(i + 8, many + 1))) + " = " + ", ".join(["ZERO"] * (min(i + 8, many + 1) - i)))
a += ["\tfor t, e in score do", "\t\tif e > 1e-6 then", "\t\t\te /= total", f"\t\t\tlocal {names('w', 64, ': vector')} = unpack(V[t * 2 - 1])", f"\t\t\tlocal {', '.join(f'w{j}: vector' for j in range(65, many + 1))} = unpack(V[t * 2])"]
a += lines([f"s{j} += w{j} * e" for j in range(1, many + 1)], 8, "\t\t\t") + ["\t\tend", "\tend"] + lines([f"out[{j}] = s{j}" for j in range(1, many + 1)], 8, "\t") + ["end"]
open(ROOT + "/src/server/Model/Columns.luau", "w", encoding="utf8", newline="\n").write((HEAD + "\n".join(a) + "\n" + TAIL).replace("RRR - 1", str(RUN - 1)).replace("RRR", str(RUN)).replace("LLL", str(L)))
