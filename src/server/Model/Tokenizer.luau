--!strict
-- Byte-level BPE for Qwen, limited to the word-pieces the shrunk model kept.
-- Ids here are positions in the kept list (0-based), in the original merge order,
-- so "merge the pair whose result has the lowest id" is the original algorithm.
local Tokenizer = {}
Tokenizer.__index = Tokenizer

export type Tokenizer = typeof(setmetatable({} :: { pieces: { string }, rank: { [string]: number }, special: { [string]: number } }, Tokenizer))

-- data: u32 count, then for each piece a u8 length and its bytes. special: name -> id.
function Tokenizer.new(data: buffer, special: { [string]: number }): Tokenizer
	local n, o = buffer.readu32(data, 0), 4
	local pieces, rank = table.create(n, ""), {}
	for i = 1, n do
		local len = buffer.readu8(data, o)
		local s = buffer.readstring(data, o + 1, len)
		pieces[i] = s
		rank[s] = i - 1
		o += 1 + len
	end
	return setmetatable({ pieces = pieces, rank = rank, special = special }, Tokenizer)
end

local LETTER = "[%a\128-\255]"
local function nextWord(s: string, i: number): number
	local c = string.sub(s, i, i)
	if c == "'" then
		local two = string.lower(string.sub(s, i + 1, i + 2))
		if two == "re" or two == "ve" or two == "ll" then return i + 2 end
		local one = string.sub(two, 1, 1)
		if one == "s" or one == "t" or one == "m" or one == "d" then return i + 1 end
	end
	local _, e = string.find(s, "^[^\r\n%w\128-\255]?" .. LETTER .. "+", i)
	if e then return e end
	if string.find(c, "%d") then return i end
	_, e = string.find(s, "^ ?[^%s%w\128-\255]+[\r\n]*", i)
	if e then return e end
	_, e = string.find(s, "^%s*[\r\n]+", i)
	if e then return e end
	_, e = string.find(s, "^%s+", i)
	assert(e, "tokenizer: no rule matched")
	if e < #s and e > i then return e - 1 end -- leave one space for the next word
	return e
end

local function bpe(self: Tokenizer, word: string, out: { number })
	local rank = self.rank
	local whole = rank[word]
	if whole then table.insert(out, whole) return end
	local parts = string.split(word, "")
	while #parts > 1 do
		local best, at = math.huge, 0
		for i = 1, #parts - 1 do
			local r = rank[parts[i] .. parts[i + 1]]
			if r and r < best then best, at = r, i end
		end
		if at == 0 then break end
		parts[at] ..= parts[at + 1]
		table.remove(parts, at + 1)
	end
	for _, p in parts do table.insert(out, rank[p]) end
end

-- Plain text only: anything that looks like a control mark, such as <|im_end|>, is encoded as ordinary letters.
function Tokenizer.encode(self: Tokenizer, text: string, out: { number }?): { number }
	local ids = out or {}
	local i, n = 1, #text
	while i <= n do
		local e = nextWord(text, i)
		bpe(self, string.sub(text, i, e), ids)
		i = e + 1
	end
	return ids
end

function Tokenizer.decode(self: Tokenizer, ids: { number }): string
	local t = table.create(#ids, "")
	for i, id in ids do t[i] = self.pieces[id + 1] or "" end
	return table.concat(t)
end

-- Conversation pieces in Qwen's chat format, with thinking switched off.
function Tokenizer.system(self: Tokenizer, text: string): { number }
	local sp, ids = self.special, {}
	table.insert(ids, sp.im_start); self:encode("system\n" .. text, ids)
	table.insert(ids, sp.im_end); self:encode("\n", ids)
	return ids
end
-- What stands before every question. It is always the same, so it is read ahead of time.
function Tokenizer.head(self: Tokenizer): { number }
	local ids = { self.special.im_start }
	return self:encode("user\n", ids)
end
-- short: 6 marks behind the question and not 9, for the same answers (81.2% of 69 questions right, with all 9 76.8%,
-- give or take 5; tools/effort.py marks:least, 2026-12-29).
function Tokenizer.user(self: Tokenizer, text: string, thinks: boolean?, short: boolean?): { number } -- comes after head()
	local sp, ids = self.special, {}
	self:encode(text, ids)
	if short and not thinks then
		table.insert(ids, sp.im_end); table.insert(ids, sp.im_start); self:encode("assistant\n", ids)
		table.insert(ids, sp.think_end); return self:encode("\n\n", ids)
	end
	table.insert(ids, sp.im_end); self:encode("\n", ids)
	table.insert(ids, sp.im_start); self:encode("assistant\n", ids)
	table.insert(ids, sp.think)
	if thinks then return self:encode("\n", ids) end -- it goes on thinking from here
	self:encode("\n\n", ids)
	table.insert(ids, sp.think_end); self:encode("\n\n", ids)
	return ids
end

return Tokenizer
