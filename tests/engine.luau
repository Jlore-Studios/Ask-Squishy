local count = tonumber(require("@lune/process").args[1]) or 1; local steps = tonumber(require("@lune/process").args[2]) or 30
local H = require("./harness"); local fs, serde = require("@lune/fs"), require("@lune/serde")
local E = serde.decode("json", fs.readFile(H.build .. "/ref/expect.json")); local ref = buffer.fromstring(fs.readFile(H.build .. "/ref/logits.bin"))
local V, worst, same, t0 = H.man.vocab, 0, 0, os.clock()
H.workers(count, H.file(), function(e, id)
	if id == 1 then print(string.format("loaded in %.1f s", os.clock() - t0)) end
	e.exact = true; local s = e:state(); local t1, sum, n = os.clock(), 0, 0
	for i = 1, steps do
		e:step(s, E.prompt[i], true)
		for v = e.words.lo * 12, math.min(e.words.hi * 12, V) - 1 do local d = math.abs(buffer.readf32(e.logits, v * 4) - buffer.readf32(ref, ((i - 1) * V + v) * 4)); sum += d; n += 1; if d > worst then worst = d end end
		local b = e:best(5)
		if id == 1 then if b[1][1] == E.top[i][1] then same += 1 else print("step", i, "chose", b[1][1], b[1][2], "expected", E.top[i][1]) end end
	end
	if id == count then print(string.format("%d worker(s): average difference %.4f, largest %.4f, %.3f s a word-piece in all", count, sum / n, worst, (os.clock() - t1) / steps)) end
end)
print("same first choice at", same, "of", steps)
