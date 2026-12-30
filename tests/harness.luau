-- Loads the game's own modules in Lune, with machine code on, and runs several workers as coroutines.
local fs, serde, luau = require("@lune/fs"), require("@lune/serde"), require("@lune/luau")
local H = {}
H.build = require("@lune/process").env.SQUISHY_BUILD or "build" -- where the model files are, for a second checkout
H.native = not table.find(require("@lune/process").args, "slow") -- "slow": without machine code, as on Roblox now
function H.module(name: string, ...)
	local s = fs.readFile(if name:find("%.luau$") then name else "src/server/Model/" .. name .. ".luau")
	s = s:gsub('require%(script%.Parent%.%w+%)', "(...)")
	s = s:gsub("buffer%.readvectorf32x3%(([^(),]+), ([^(),]+)%)", "vector.create(buffer.readf32(%1, %2), buffer.readf32(%1, %2 + 4), buffer.readf32(%1, %2 + 8))")
	s = s:gsub("buffer%.writevectorf32x3%(([^(),]+), ([^(),]+), ([^(),]+)%)", "buffer.writef32(%1, %2, %3.x) buffer.writef32(%1, %2 + 4, %3.y) buffer.writef32(%1, %2 + 8, %3.z)")
	return luau.load(luau.compile(s, { optimizationLevel = 2, debugLevel = 1 }), { debugName = name, codegenEnabled = H.native })(...)
end
H.Kernel = H.module("Kernel"); H.Loader = H.module("Loader"); H.Tokenizer = H.module("Tokenizer"); H.Engine = H.module("Engine"); H.Columns = H.module("Columns"); H.math = if table.find(require("@lune/process").args, "columns") then H.Columns else H.Kernel
H.man = serde.decode("json", fs.readFile(H.build .. "/model/squishy.json"))
function H.file()
	local b = buffer.fromstring(fs.readFile(H.build .. "/model/squishy.bin"))
	return function(o, _n) return b, o end
end
-- Runs body(engine) on `count` workers; swap really copies between their separate buffers.
function H.workers(count: number, read, body)
	local box, threads = {}, {}
	for id = 1, count do
		local comm = { id = id, count = count }
		function comm.swap(buf, r)
			box[id] = buf
			coroutine.yield()
			for w = 1, count do if w ~= id then buffer.copy(buf, r[w * 2 - 1], box[w], r[w * 2 - 1], r[w * 2] - r[w * 2 - 1]) end end
			coroutine.yield()
		end
		if count == 1 then comm.swap = function() end end
		threads[id] = coroutine.create(function() body(H.Engine.new(H.Loader.source(H.man, read, function() end), comm, H.math), id) end)
	end
	while true do
		local alive = false
		for _, t in threads do
			if coroutine.status(t) ~= "dead" then alive = true; local ok, e = coroutine.resume(t); if not ok then error(tostring(e) .. "\n" .. debug.traceback(t)) end end
		end
		if not alive then break end
	end
end
return H
