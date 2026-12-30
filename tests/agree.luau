-- Does the faster engine (Columns) say the same as the exact one (Kernel)? Both read the same real answers
-- (the original model's, tools/reference.py) piece by piece; what counts is their first choice for the next piece. agree.luau [first] [answers]
local H = require("./harness"); local serde, fs, process = require("@lune/serde"), require("@lune/fs"), require("@lune/process")
local first, most = tonumber(process.args[1]) or 1, tonumber(process.args[2]) or 3
local read = H.file(); local b, o = read(H.man.words.offset, 0); local d = buffer.create(H.man.words.bytes); buffer.copy(d, 0, b, o, H.man.words.bytes)
local tok = H.Tokenizer.new(d, H.man.special)
local answers = serde.decode("json", fs.readFile(H.build .. "/ref/reference.json"))
local function run(math_)
	local out = {}
	H.math = math_
	H.workers(1, read, function(e)
		for a = first, math.min(#answers, first + most - 1) do
			local s = e:restore(read, H.man.states.chat, function() end)
			for _, t in tok:head() do e:step(s, t) end
			local ask, said = tok:user(answers[a].q), tok:encode(answers[a].answer)
			for i, t in ask do e:step(s, t, i == #ask) end
			for i = 1, math.min(#said, 25) do
				local best = e:best(2)
				table.insert(out, { best[1][1], best[1][2] - best[2][2], best[2][1] })
				e:step(s, said[i], true)
			end
		end
	end)
	return out
end
local t = os.clock(); local old = run(H.Kernel); local t1 = os.clock(); local new = run(H.Columns); local t2 = os.clock()
local same, near = 0, {}
for i, x in old do if x[1] == new[i][1] then same += 1 else table.insert(near, string.format("%q or %q: ahead by %.3f", tok:decode({ x[1] }), tok:decode({ new[i][1] }), x[2])) end end
print(string.format("same first choice %d of %d (%.0f s and %.0f s)", same, #old, t1 - t, t2 - t1)); for _, n in near do print("  ", n) end
