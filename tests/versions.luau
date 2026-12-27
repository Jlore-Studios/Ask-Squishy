-- Versions of Columns.luau against each other, in turns on the same weights: versions.luau slow FILE...
local H = require("./harness"); local fs, luau, process = require("@lune/fs"), require("@lune/luau"), require("@lune/process")
local source = H.Loader.source(H.man, H.file(), function() end); local list = {}
local name = "layers.3.mlp.gate_proj.weight"; local cols = source.tensors[name].cols; local x, y = buffer.create(cols * 4), buffer.create(100 * 48)
for i = 0, cols - 1 do buffer.writef32(x, i * 4, math.sqrt(-2 * math.log(math.random() + 1e-12)) * math.cos(math.random() * 6.2832)) end
for _, f in process.args do if f ~= "slow" then
	local C = luau.load(luau.compile(fs.readFile(f), { optimizationLevel = 2, debugLevel = 1 }), { debugName = f, codegenEnabled = H.native })()
	local p = C.input(cols); C.round(x, cols, p); table.insert(list, { f = f, C = C, m = C.matrix(source, name, 0, 100), p = p, t = {} })
end end
for _ = 1, 150 do for _, v in list do local t = os.clock(); v.C.mul(v.m, v.p, y, 0); table.insert(v.t, os.clock() - t) end end
for _, v in list do table.sort(v.t); print(string.format("%s: best %.2f, middle %.2f ns a weight", v.f, v.t[1] / (1200 * cols) * 1e9, v.t[75] / (1200 * cols) * 1e9)) end
