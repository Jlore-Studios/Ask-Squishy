-- A conversation of three questions with everything the game does: a copied memory, the start read ahead.
local H = require("./harness"); local serde, fs = require("@lune/serde"), require("@lune/fs")
local read = H.file(); local b, o = read(H.man.words.offset, 0); local d = buffer.create(H.man.words.bytes); buffer.copy(d, 0, b, o, H.man.words.bytes)
local tok = H.Tokenizer.new(d, H.man.special)
local sp = H.man.special
H.workers(1, H.file(), function(e)
	local base = e:restore(H.file(), H.man.states.chat, function() end)
	for _, t in tok:head() do e:step(base, t) end
	local s, todo = base, {}
	for _, q in { "What is your name?", "Why is the sky blue?", "Who wrote Romeo and Juliet?" } do
		s = e:copy(s)
		local ids = table.clone(todo); for _, t in tok:user(q) do table.insert(ids, t) end
		for i, t in ids do e:step(s, t, i == #ids) end
		local got, pending = {}, nil
		for _ = 1, 40 do
			pending = e:best(5)[1][1]
			if pending == sp.im_end then break end
			table.insert(got, pending); e:step(s, pending, true); pending = nil
		end
		todo = { sp.im_end, tok:encode("\n")[1] }; for _, t in tok:head() do table.insert(todo, t) end
		print(q, "->", tok:decode(got))
	end
end)
