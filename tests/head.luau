local H = require("./harness"); local fs, serde = require("@lune/fs"), require("@lune/serde")
local E = serde.decode("json", fs.readFile("build/ref/expect.json")); local ref = buffer.fromstring(fs.readFile("build/ref/head.bin"))
-- only the first layer is loaded, so this takes seconds
local read, first = H.file(), {}
H.workers(1, function(o, n) return read(o, n) end, function(e)
	local s = e:state(); local mix, o
	for t = 0, 3 do
		local real = e.trace
		e.trace = function(i) if i == 1 then
			local base = t * 8192
			local function err(b, at, from, n) local d, m = 0, 0; for c = 0, n - 1 do local r = buffer.readf32(ref, (base + from + c) * 4); d += (buffer.readf32(b, (at + c) * 4) - r) ^ 2; m += r * r end; return string.format("%.5f", math.sqrt(d / m)) end
			error({ err(first.mix, 0, 0, 2048), err(first.mix, 2048, 2048, 2048), err(first.mix, 4096, 4096, 2048), first.o and (function() local l = {}; for h = 0, 15 do table.insert(l, err(first.o, h * 128, 6144 + h * 128, 128)) end; return table.concat(l, " ") end)() })
		end end
		e.comm.swap = function(b, r) if r == e.rZ then first.mix = b elseif r == e.rO then first.o = buffer.create(8192); buffer.copy(first.o, 0, b) end end
		local ok, r = pcall(e.step, e, s, E.prompt[t + 1], false)
		print("piece", t, "q", r[1], "k", r[2], "v", r[3], "\n  heads", r[4])
	end
end)
