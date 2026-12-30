-- The new multiplying against the old, on real weights: same answers? How fast? (tests/kernel.luau, seconds)
local H = require("./harness")
local fs, luau = require("@lune/fs"), require("@lune/luau")
local function load(name: string, native: boolean, ...) return luau.load(luau.compile(fs.readFile("src/server/Model/" .. name .. ".luau"):gsub("require%(script%.Parent%.%w+%)", "(...)"), { optimizationLevel = 2, debugLevel = 1 }), { debugName = name, codegenEnabled = native })(...) end
local Columns, Kernel = load("Columns", false), load("Kernel", false)
local source = H.Loader.source(H.man, H.file(), function() end)
for _, name in { "layers.3.mlp.gate_proj.weight", "layers.3.mlp.down_proj.weight", "embed_tokens.weight" } do
	local t = source.tensors[name]
	local hi = t.blocks // 2
	local w, s = buffer.create(hi * t.cols * 32), buffer.create(hi * t.cols // 32 * 48)
	source.fill(t, 0, hi, w, s, Kernel.expand)
	local old = { rows = t.rows, cols = t.cols, blocks = t.blocks, lo = 0, hi = hi, w = w, s = s }
	local t0 = os.clock(); local new = Columns.matrix(source, name, 0, hi); local filled = os.clock() - t0
	local x = buffer.create(t.cols * 4)
	for i = 0, t.cols - 1 do buffer.writef32(x, i * 4, math.sqrt(-2 * math.log(math.random() + 1e-12)) * math.cos(math.random() * 6.2832)) end
	local a, b = buffer.create(hi * 48), buffer.create(hi * 48)
	local input, picks = Kernel.input(t.cols), Columns.input(t.cols)
	local weights = hi * 12 * t.cols
	local function best(f) f(); local m = 1e9; for _ = 1, 4 do local c = os.clock(); f(); m = math.min(m, os.clock() - c) end return m / weights * 1e9 end
	Kernel.round(x, t.cols, input)
	local was = best(function() Kernel.mul(old, input, a, 0) end)
	print(string.format("%s: old %.2f ns a weight, filling %.2f ns", name, was, filled / weights * 1e9))
	Columns.round(x, t.cols, picks)
	local now = best(function() Columns.mul(new, picks, b, 0) end)
	local err, all = 0, 0
	for i = 0, hi * 12 - 1 do local p, q = buffer.readf32(a, i * 4), buffer.readf32(b, i * 4); err += (p - q) ^ 2; all += p * p end
	print(string.format("   new: %.2f ns a weight, %.2f times as fast, off by %.3f%%", now, was / now, math.sqrt(err / all) * 100))
	assert(math.sqrt(err / all) < 0.01, "too far off")
	local r1, r2 = buffer.create(t.cols * 4), buffer.create(t.cols * 4)
	if new.words then for _, row in { 0, 4, 11, 100 } do Kernel.row(old, row, r1); Columns.row(new, row, r2); for i = 0, t.cols - 1 do assert(math.abs(buffer.readf32(r1, i * 4) - buffer.readf32(r2, i * 4)) < 1e-6, "row " .. row) end end end
end
