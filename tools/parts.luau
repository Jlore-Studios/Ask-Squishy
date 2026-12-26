-- build/model/squishy.bin -> build/parts/squishy-NN.rbxm: the model as private model assets, each under
-- Roblox's 20 MB upload limit. Part 1 also carries the table of contents.
local fs, roblox = require("@lune/fs"), require("@lune/roblox")
local base64 = require("./base64")
local PIECE, EACH = 147456, 98
local d = buffer.fromstring(fs.readFile("build/model/squishy.bin"))
local pieces = math.ceil(buffer.len(d) / PIECE)
if not fs.isDir("build/parts") then fs.writeDir("build/parts") end
local biggest, parts = 0, math.ceil(pieces / EACH)
for part = 1, parts do
	local f = roblox.Instance.new("Folder"); f.Name = "Squishy" .. part
	if part == 1 then local i = roblox.Instance.new("StringValue"); i.Name = "Index"; i.Value = fs.readFile("build/model/squishy.json"); i.Parent = f end
	for n = (part - 1) * EACH + 1, math.min(part * EACH, pieces) do
		local at = (n - 1) * PIECE
		local v = roblox.Instance.new("StringValue"); v.Name = tostring(n)
		v.Value = base64(d, at, math.min(PIECE, buffer.len(d) - at)); v.Parent = f
	end
	local out = roblox.serializeModel({ f })
	biggest = math.max(biggest, #out)
	fs.writeFile(string.format("build/parts/squishy-%02d.rbxm", part), out)
end
print(parts, "files,", pieces, "pieces, biggest", biggest, "bytes")
