"""Writes src/server/Model/Columns.luau: the loops that multiply, one for every number of columns, written out
because the interpreter pays for each step of a loop."""
import os, sys
RUN, L = (int(x) for x in (sys.argv[1:3] or (8, 32768))) # columns summed at a time, and how far apart the two numbers are
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = '''--!strict
--!optimize 2
-- Written by tools/columns.py. Matrix x vector for servers without machine code, where every instruction costs
-- the same few nanoseconds whatever it does. So each one has to do as much as it can: a vector holds six
-- weights (three lanes, two whole numbers in each: low + LLL * high) and a multiply works on all six.
-- Weights are kept column by column, which makes it free to leave out the columns whose input is (almost) zero.
-- At most RRR columns are summed at a time: 31 * 63 * RRR stays below half of LLL, so the low number can be told
-- from the high one. A lane keeps 24 bits, so the low number loses a little to rounding. Short sums, a small
-- distance and adding in pairs keep that down (tools/rounding.py: what it does to the answers).
local Columns = {}
local L = LLL
local B = 1.5 * 2 ^ 23 * L
local BIG = vector.create(B, B, B) -- adding and taking it away leaves whole multiples of L
local ZERO = vector.zero
local floor, abs = math.floor, math.abs

export type Matrix = { rows: number, cols: number, lo: number, hi: number, n: number, w: { { vector } }, low: { { vector } }, high: { { vector } }, none: { vector } }
export type Picks = { count: { number }, col: { number }, x: { number }, k: { number } }

local TRIPLE: { vector } = {}
local function triples()
	if #TRIPLE > 0 then return end
	TRIPLE = table.create(262144, ZERO)
	local i = 0
	for c = -32, 31 do for b = -32, 31 do for a = -32, 31 do i += 1; TRIPLE[i] = vector.create(a, b, c) end end end
end
-- source.raw(t, lo, hi, each, scales): each(first block, how many, buffer, offset, bytes a block), 9 bytes a column; then the scales
function Columns.matrix(source: any, name: string, lo: number, hi: number): Matrix
	local t = source.tensors[name]
	local n, cols, groups = (hi - lo) * 2, t.cols, t.cols // 32
	local w, low, high = table.create(cols), table.create(groups), table.create(groups)
	for c = 1, cols do w[c] = table.create(n, ZERO) end
	for g = 1, groups do low[g], high[g] = table.create(n, ZERO), table.create(n, ZERO) end
	triples()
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
				local function three(at: number, by: number): vector return vector.create(buffer.readu16(b, at) * t.unit * by, buffer.readu16(b, at + 2) * t.unit * by, buffer.readu16(b, at + 4) * t.unit * by) end
				low[g][(block - lo) * 2 + v], high[g][(block - lo) * 2 + v] = three(o, 1), three(o + 6, 1 / L)
				o += 12
			end
		end
	end)
	return { rows = t.rows, cols = cols, blocks = t.blocks, lo = lo, hi = hi, n = n, w = w, low = low, high = high, none = table.create(n, ZERO) } :: any
end

-- Rounds x to +-63 in groups of 32 and lists the columns that aren't zero (made up to a multiple of four).
-- Leaving out more than the zeros isn't worth it: 16% less work changed 9% of the word choices (tools/skip.py).
function Columns.round(x: buffer, n: number, p: Picks, skip: number?)
	local skip = skip or 0
	local at = 0
	local col, val = p.col, p.x
	for g = 1, n // 32 do
		local o, top = g * 128 - 128, 1e-9
		for i = o, o + 124, 4 do
			local v = abs(buffer.readf32(x, i))
			if v > top then top = v end
		end
		local inv, c, many = 63 / top, g * 32 - 32, 0
		for i = o, o + 124, 4 do
			local v = floor(buffer.readf32(x, i) * inv + 0.5)
			c += 1
			if v > skip or v < -skip then
				at += 1; many += 1
				col[at] = c; val[at] = v
			end
		end
		while many % 4 ~= 0 do at += 1; many += 1; col[at] = c; val[at] = 0 end
		p.count[g], p.k[g] = many, top / 63
	end
end
-- The best rows of m * x, for choosing the next word-piece: a rough look at all rows with the larger inputs only,
-- then the exact sums of the most promising. It held the true first choice 369 times out of 369 (tools/shortcuts.py).
local ROUGH, FEW = 18, 64
function Columns.best(m: Matrix, x: buffer, exact: Picks, rough: Picks, from: number, to: number): { { number } }
	Columns.round(x, m.cols, exact); Columns.round(x, m.cols, rough, ROUGH)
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
			for run = p + 1, p + many, RRR do
				local s: vector = ZERO
				for i = run, math.min(run + RRR - 1, p + many) do s += w[col[i]][v] * val[i] end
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
function Columns.input(_most: number): Picks return { count = {}, col = {}, x = {}, k = {} } end

type Loop = (w: { { vector } }, col: { number }, x: { number }, p: number, k: number, low: { vector }, high: { vector }, lo: { vector }, hi: { vector }) -> ()
local LOOPS: { Loop } = {}
local two: any -- two whole groups in one go
'''
TAIL = '''
-- m * x for rows lo*12 .. hi*12-1: two lists that take turns, three rows from the first, three from the second.
function Columns.sum(m: Matrix, picks: Picks): ({ vector }, { vector })
	local lo, hi = table.clone(m.none), table.clone(m.none)
	local w, col, x, k, p = m.w, picks.col, picks.x, picks.k, 0
	local groups, count, g = m.cols // 32, picks.count, 1
	while g <= groups do
		local many = count[g]
		if many == 32 and g < groups and count[g + 1] == 32 then
			two(w, col, x, p, k[g], k[g + 1], m.low[g], m.high[g], m.low[g + 1], m.high[g + 1], lo, hi)
			p += 64; g += 2
		else
			if many > 0 then LOOPS[many // 4](w, col, x, p, k[g], m.low[g], m.high[g], lo, hi); p += many end
			g += 1
		end
	end
	return lo, hi
end
-- The same into dst (f32), where byte `at` is row 0.
function Columns.mul(m: Matrix, picks: Picks, dst: buffer, at: number)
	local lo, hi = Columns.sum(m, picks)
	local d = at + m.lo * 48
	for v, a: vector in lo do
		local b: vector = hi[v]
		buffer.writef32(dst, d, a.x); buffer.writef32(dst, d + 4, a.y); buffer.writef32(dst, d + 8, a.z)
		buffer.writef32(dst, d + 12, b.x); buffer.writef32(dst, d + 16, b.y); buffer.writef32(dst, d + 20, b.z)
		d += 24
	end
end

-- Reads one row back out (used to look up a word-piece's vector). The row must be in lo..hi.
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
'''
def pairs(l): # a + b + c + d as (a + b) + (c + d): as many additions, less rounding
    return l[0] if len(l) == 1 else f"({pairs(l[:len(l) // 2])} + {pairs(l[len(l) // 2:])})"
def body(a, n, groups): # n columns in groups with their own scales, RUN at a time: s is the sum, u its high half
    each = n // len(groups); lo, hi, v = [], [], 0
    for g, (k, low, high) in enumerate(groups):
        us, ls = [], []
        for i in range(g * each + 1, (g + 1) * each + 1, RUN):
            v += 1
            a.append(f"\t\tlocal s{v}: vector = " + pairs([f"c{j}[r] * x{j}" for j in range(i, min(i + RUN, (g + 1) * each + 1))]))
            a.append(f"\t\tlocal u{v}: vector = s{v} + BIG - BIG")
            us.append(f"u{v}"); ls.append(f"(s{v} - u{v})")
        lo.append(f"{pairs(ls)} * {k} * {low}"); hi.append(f"{pairs(us)} * {k} * {high}")
    a.append("\t\tlo[r] += " + " + ".join(lo)); a.append("\t\thi[r] += " + " + ".join(hi))
out = [HEAD]
for n in range(4, 33, 4):
    a = [f"LOOPS[{n//4}] = function(w, col, x, p, k, low, high, lo, hi)"]
    for i in range(1, n + 1, 8):
        r = range(i, min(i + 8, n + 1))
        a.append("\tlocal " + ", ".join(f"c{j}: {{ vector }}" for j in r) + " = " + ", ".join(f"w[col[p + {j}]]" for j in r))
        a.append("\tlocal " + ", ".join(f"x{j}" for j in r) + " = " + ", ".join(f"x[p + {j}]" for j in r))
    a.append("\tlocal BIG: vector = BIG")
    a.append("\tfor r, scale: vector in low do")
    body(a, n, [("k", "scale", "high[r]")])
    a += ["\tend", "end"]
    out.append("\n".join(a))
a = ["two = function(w: { { vector } }, col: { number }, x: { number }, p: number, k: number, k2: number, low: { vector }, high: { vector }, low2: { vector }, high2: { vector }, lo: { vector }, hi: { vector })"]
for i in range(1, 65, 8):
    a.append("\tlocal " + ", ".join(f"c{j}: {{ vector }}" for j in range(i, i + 8)) + " = " + ", ".join(f"w[col[p + {j}]]" for j in range(i, i + 8)))
    a.append("\tlocal " + ", ".join(f"x{j}" for j in range(i, i + 8)) + " = " + ", ".join(f"x[p + {j}]" for j in range(i, i + 8)))
a.append("\tlocal BIG: vector = BIG")
a.append("\tfor r, scale: vector in low do")
body(a, 64, [("k", "scale", "high[r]"), ("k2", "low2[r]", "high2[r]")])
a += ["\tend", "end"]
out.append("\n".join(a))
open(ROOT + "/src/server/Model/Columns.luau", "w", encoding="utf8", newline="\n").write((out[0] + "\n".join(out[1:]) + "\n" + TAIL).replace("RRR - 1", str(RUN - 1)).replace("RRR", str(RUN)).replace("LLL", str(L)))
