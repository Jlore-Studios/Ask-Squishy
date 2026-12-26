-- ns a weight for the matrix kernel, with and without machine code
local fs, luau = require("@lune/fs"), require("@lune/luau")
for _, native in { true, false } do
	local K = luau.load(luau.compile(fs.readFile("src/server/Model/Kernel.luau"), { optimizationLevel = 2, debugLevel = 1 }), { codegenEnabled = native })()
	local cols, blocks = 1024, 64; local w, s = buffer.create(blocks * cols * 32), buffer.create(blocks * (cols / 32) * 48)
	for i = 0, blocks * cols * 4 - 1 do buffer.writef64(w, i * 8, (i % 31) * 4294967297) end
	local x = buffer.create(4096); for i = 0, 1023 do buffer.writef32(x, i * 4, math.sin(i)) end
	local xi, xs, out, r = buffer.create(8192), {}, buffer.create(blocks * 48), {}; K.round(x, 1024, xi, xs)
	for t = 1, 4 do local a = os.clock(); for i = 1, 10 do K.mul({ w = w, s = s, cols = cols, lo = 0, hi = blocks }, xi, xs, out, 0) end; table.insert(r, string.format("%.2f", (os.clock() - a) / 10 / (blocks * 12 * cols) * 1e9)) end
	print(if native then "machine code:" else "interpreted:", table.concat(r, " "))
end
