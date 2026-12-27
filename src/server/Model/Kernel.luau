--!native
--!strict
--!optimize 2
-- Matrix x vector for 6-bit weights. Rows are kept in blocks of 12: three rows share one f64
-- (17-bit lanes), and four of those are summed at once. Inputs are rounded to +-63 per 32
-- columns, so a lane never passes 31 * 63 * 32 = 62,496 < 2^16 and the sums are exact.
local Kernel = {}

local L1, L2 = 2 ^ 17, 2 ^ 34
local I1, I2 = 2 ^ -17, 2 ^ -34
local floor, abs = math.floor, math.abs

export type Matrix = { rows: number, cols: number, lo: number, hi: number, w: buffer, s: buffer }

-- Expands `count` columns (9 bytes each: four triples of 18 bits) from src into four f64s each.
local BIAS = 32 + 32 * L1 + 32 * L2
function Kernel.expand(src: buffer, so: number, dst: buffer, at: number, count: number)
	for bit = so * 8, (so + count * 9 - 9) * 8, 72 do
		local a, b, c, d = buffer.readbits(src, bit, 18), buffer.readbits(src, bit + 18, 18), buffer.readbits(src, bit + 36, 18), buffer.readbits(src, bit + 54, 18)
		buffer.writef64(dst, at, a % 64 + a // 64 % 64 * L1 + a // 4096 * L2 - BIAS)
		buffer.writef64(dst, at + 8, b % 64 + b // 64 % 64 * L1 + b // 4096 * L2 - BIAS)
		buffer.writef64(dst, at + 16, c % 64 + c // 64 % 64 * L1 + c // 4096 * L2 - BIAS)
		buffer.writef64(dst, at + 24, d % 64 + d // 64 % 64 * L1 + d // 4096 * L2 - BIAS)
		at += 32
	end
end

function Kernel.matrix(source: any, name: string, lo: number, hi: number): Matrix
	local t = source.tensors[name]
	local w, s = buffer.create((hi - lo) * t.cols * 32), buffer.create((hi - lo) * (t.cols // 32) * 48)
	source.fill(t, lo, hi, w, s, Kernel.expand)
	return { rows = t.rows, cols = t.cols, blocks = t.blocks, lo = lo, hi = hi, w = w, s = s } :: any
end
export type Input = { xi: buffer, xs: { number } }
function Kernel.input(most: number): Input return { xi = buffer.create(most * 8), xs = table.create(most // 32, 0) } end

-- Rounds x to +-63 in groups of 32; xi gets the whole numbers, xs the group scales.
function Kernel.round(x: buffer, n: number, input: Input)
	local xi, xs = input.xi, input.xs
	for g = 0, n // 32 - 1 do
		local o, top = g * 128, 1e-9
		for i = o, o + 124, 4 do
			local v = abs(buffer.readf32(x, i))
			if v > top then top = v end
		end
		local inv = 63 / top
		xs[g + 1] = top / 63
		for i = o, o + 124, 4 do
			buffer.writef64(xi, i * 2, floor(buffer.readf32(x, i) * inv + 0.5))
		end
	end
end

-- Writes rows lo*12 .. hi*12-1 of m * x into dst (f32), starting at byte `at` for row 0.
function Kernel.mul(m: Matrix, input: Input, dst: buffer, at: number)
	local w, s, groups = m.w, m.s, m.cols // 32
	local xi, xs = input.xi, input.xs
	local o, so, d = 0, 0, at + m.lo * 48
	for _ = m.lo, m.hi - 1 do
		local r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
		local c = 0
		for g = 1, groups do
			local s0, s1, s2, s3 = 0, 0, 0, 0
			for _ = 1, 8 do
				local a, b, e, f = buffer.readf64(xi, c), buffer.readf64(xi, c + 8), buffer.readf64(xi, c + 16), buffer.readf64(xi, c + 24)
				s0 += buffer.readf64(w, o) * a + buffer.readf64(w, o + 32) * b + buffer.readf64(w, o + 64) * e + buffer.readf64(w, o + 96) * f
				s1 += buffer.readf64(w, o + 8) * a + buffer.readf64(w, o + 40) * b + buffer.readf64(w, o + 72) * e + buffer.readf64(w, o + 104) * f
				s2 += buffer.readf64(w, o + 16) * a + buffer.readf64(w, o + 48) * b + buffer.readf64(w, o + 80) * e + buffer.readf64(w, o + 112) * f
				s3 += buffer.readf64(w, o + 24) * a + buffer.readf64(w, o + 56) * b + buffer.readf64(w, o + 88) * e + buffer.readf64(w, o + 120) * f
				c += 32; o += 128
			end
			local k = xs[g]
			local h = floor(s0 * I2 + 0.5); s0 -= h * L2
			local q = floor(s0 * I1 + 0.5)
			r0 += (s0 - q * L1) * k * buffer.readf32(s, so); r1 += q * k * buffer.readf32(s, so + 4); r2 += h * k * buffer.readf32(s, so + 8)
			h = floor(s1 * I2 + 0.5); s1 -= h * L2
			q = floor(s1 * I1 + 0.5)
			r3 += (s1 - q * L1) * k * buffer.readf32(s, so + 12); r4 += q * k * buffer.readf32(s, so + 16); r5 += h * k * buffer.readf32(s, so + 20)
			h = floor(s2 * I2 + 0.5); s2 -= h * L2
			q = floor(s2 * I1 + 0.5)
			r6 += (s2 - q * L1) * k * buffer.readf32(s, so + 24); r7 += q * k * buffer.readf32(s, so + 28); r8 += h * k * buffer.readf32(s, so + 32)
			h = floor(s3 * I2 + 0.5); s3 -= h * L2
			q = floor(s3 * I1 + 0.5)
			r9 += (s3 - q * L1) * k * buffer.readf32(s, so + 36); r10 += q * k * buffer.readf32(s, so + 40); r11 += h * k * buffer.readf32(s, so + 44)
			so += 48
		end
		buffer.writef32(dst, d, r0); buffer.writef32(dst, d + 4, r1); buffer.writef32(dst, d + 8, r2)
		buffer.writef32(dst, d + 12, r3); buffer.writef32(dst, d + 16, r4); buffer.writef32(dst, d + 20, r5)
		buffer.writef32(dst, d + 24, r6); buffer.writef32(dst, d + 28, r7); buffer.writef32(dst, d + 32, r8)
		buffer.writef32(dst, d + 36, r9); buffer.writef32(dst, d + 40, r10); buffer.writef32(dst, d + 44, r11)
		d += 48
	end
end

-- Reads one row back out (used to look up a word-piece's vector). The row must be in lo..hi.
function Kernel.row(m: Matrix, row: number, dst: buffer)
	local block, inBlock = row // 12, row % 12
	local triple, lane = inBlock // 3, inBlock % 3
	local o = ((block - m.lo) * m.cols * 4 + triple) * 8
	local so = ((block - m.lo) * (m.cols // 32) * 12 + inBlock) * 4
	for c = 0, m.cols - 1 do
		local v = buffer.readf64(m.w, o + c * 32)
		local h = floor(v * I2 + 0.5); v -= h * L2
		local q = floor(v * I1 + 0.5)
		local n = if lane == 0 then v - q * L1 elseif lane == 1 then q else h
		buffer.writef32(dst, c * 4, n * buffer.readf32(m.s, so + (c // 32) * 48))
	end
end

return Kernel
