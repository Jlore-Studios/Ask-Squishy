local H = require("./harness"); local fs, serde = require("@lune/fs"), require("@lune/serde")
local E = serde.decode("json", fs.readFile("build/ref/expect.json")); local ref = buffer.fromstring(fs.readFile("build/ref/trace.bin"))
H.workers(1, H.file(), function(e)
	local s = e:state()
	for t = 0, 3 do
		local line = {}
		e.trace = function(i, x)
			local d, n = 0, 0
			for c = 0, 1023 do local r = buffer.readf32(ref, ((t * 24 + i - 1) * 1024 + c) * 4); d += (buffer.readf32(x, c * 4) - r) ^ 2; n += r * r end
			table.insert(line, string.format("%.4f", math.sqrt(d / n)))
		end
		e:step(s, E.prompt[t + 1], false); print("piece", t, table.concat(line, " "))
	end
end)
