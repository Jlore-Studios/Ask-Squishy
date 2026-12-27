--!native
--!strict
--!optimize 2
-- Turns the model file into what the engine needs. `read(offset, bytes)` returns a buffer and
-- where the wanted bytes start in it; where they come from (file, web, images) is up to the caller.
local Loader = {}

local PIECE = 2 ^ 21
function Loader.source(man: any, read: (number, number) -> (buffer, number), rest: () -> ())
	local source = { tensors = man.tensors, vocab = man.vocab } :: any
	function source.floats(name: string): buffer
		local t = assert(man.floats[name], name)
		local b, o = read(t.offset, t.count * 4)
		local out = buffer.create(t.count * 4)
		buffer.copy(out, 0, b, o, t.count * 4)
		return out
	end
	function source.fill(t: any, lo: number, hi: number, w: buffer, s: buffer, expand: (buffer, number, buffer, number, number) -> ())
		local perBlock, at = t.cols * 9, 0
		local step = math.max(1, PIECE // perBlock)
		for block = lo, hi - 1, step do
			local n = math.min(step, hi - block)
			local b, o = read(t.offset + block * perBlock, n * perBlock)
			for i = 0, n - 1 do
				expand(b, o + i * perBlock, w, at, t.cols)
				at += t.cols * 32
			end
			rest()
		end
		local perScales = t.cols // man.group * 24
		local b, o = read(t.scales + lo * perScales, (hi - lo) * perScales)
		for i = 0, (hi - lo) * perScales // 2 - 1 do
			buffer.writef32(s, i * 4, buffer.readu16(b, o + i * 2) * t.unit)
		end
		rest()
	end
	function source.raw(t: any, lo: number, hi: number, each: (number, number, buffer, number, number) -> (), scales: (number, buffer, number) -> ())
		local perBlock, perScales = t.cols * 9, t.cols // man.group * 24
		local step = math.max(1, PIECE // perBlock // 4) -- small bites: without machine code each takes a while
		for block = lo, hi - 1, step do
			local n = math.min(step, hi - block)
			local b, o = read(t.offset + block * perBlock, n * perBlock)
			each(block, n, b, o, perBlock)
			rest()
		end
		local b, o = read(t.scales + lo * perScales, (hi - lo) * perScales)
		for i = 0, hi - lo - 1 do scales(lo + i, b, o + i * perScales) end
		rest()
	end
	return source
end

return Loader
