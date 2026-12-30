-- Does the stored memory give the same answers as reading the instructions afresh?
local which = require("@lune/process").args[1] or "chat"
local H = require("./harness"); local serde, fs = require("@lune/serde"), require("@lune/fs")
local P = serde.decode("json", fs.readFile(H.build .. "/ref/prompts.json"))[which]
local saved = H.man.states[which]
H.workers(1, H.file(), function(e, id)
	local d = buffer.fromstring(fs.readFile(H.build .. "/model/squishy.bin"))
	local t = os.clock()
	e.exact = table.find(require("@lune/process").args, "exact") ~= nil
	local s = e:restore(function(o, n) return d, o end, saved, function() end)
	print(string.format("restored in %.1f s, position %d", os.clock() - t, s.pos))
	assert(s.pos == P.base)
	for i, id in P.rest do e:step(s, id, i == #P.rest) end
	print("the first choices", serde.encode("json", e:best(4)))
	local got = {}
	for i = 1, P.steps do local b = e:best(1)[1][1]; table.insert(got, b); if b == P.stop then break end; e:step(s, b, true) end
	local same = 0; for i, x in got do if P.want[i] == x then same += 1 else break end end
	print(which, "first", same, "of", #got, "pieces the same as on the graphics card", #P.want); print(serde.encode("json", got))
end)
