local H = require("./harness"); local fs, serde = require("@lune/fs"), require("@lune/serde")
local read = H.file(); local b, o = read(H.man.words.offset, 0); local d = buffer.create(H.man.words.bytes); buffer.copy(d, 0, b, o, H.man.words.bytes)
local tok = H.Tokenizer.new(d, H.man.special); local E = serde.decode("json", fs.readFile("build/ref/expect.json")); local bad = 0
for _, t in E.texts do
	local got = tok:encode(t.s); local back = tok:decode(got)
	if table.find(t.ids, -1) then print("uses dropped pieces, spelled smaller:", t.s, "| survives the round trip:", back == t.s); if back ~= t.s then bad += 1 end
	elseif table.concat(got, ",") ~= table.concat(t.ids, ",") then bad += 1; print("DIFFERENT", t.s, table.concat(got, ","), table.concat(t.ids, ",")) end
end
print(#E.texts, "texts checked,", bad, "wrong")
