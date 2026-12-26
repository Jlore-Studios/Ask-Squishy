-- build/model/squishy.bin -> build/weights.rbxm: base64 pieces in StringValues, for the local test place.
local fs, roblox = require("@lune/fs"), require("@lune/roblox")
local base64 = require("./base64")
local PIECE = 147456
local t = os.clock()
local d = buffer.fromstring(fs.readFile("build/model/squishy.bin"))
local f = roblox.Instance.new("Folder"); f.Name = "Weights"; f:SetAttribute("Piece", PIECE)
local i = roblox.Instance.new("StringValue"); i.Name = "Index"; i.Value = fs.readFile("build/model/squishy.json"); i.Parent = f
local n = 0
for at = 0, buffer.len(d) - 1, PIECE do
	n += 1
	local v = roblox.Instance.new("StringValue"); v.Name = tostring(n)
	v.Value = base64(d, at, math.min(PIECE, buffer.len(d) - at)); v.Parent = f
end
fs.writeFile("build/weights.rbxm", roblox.serializeModel({ f }))
print(n, "pieces, index", #i.Value, "characters,", os.clock() - t, "s")
