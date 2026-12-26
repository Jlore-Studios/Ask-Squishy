--!strict
-- Reads the model file out of a folder of StringValues ("1", "2", ...), each holding a base64 piece
-- of the same size. The "Index" value holds the table of contents.
local EncodingService = game:GetService("EncodingService")
local HttpService = game:GetService("HttpService")
local Store = {}

function Store.index(folder: Folder): any
	return HttpService:JSONDecode((folder:WaitForChild("Index", 300) :: StringValue).Value)
end
-- Returns read(offset, bytes): a buffer, and where the wanted bytes start in it.
function Store.open(folder: Folder, seen: ((number) -> ())?): (number, number) -> (buffer, number)
	local size = folder:GetAttribute("Piece") :: number
	local at, piece = 0, nil :: buffer?
	local function get(n: number): buffer
		if at ~= n or not piece then
			local v = folder:WaitForChild(tostring(n), 300) :: StringValue
			piece, at = EncodingService:Base64Decode(buffer.fromstring(v.Value)), n
		end
		return piece :: buffer
	end
	return function(offset: number, bytes: number)
		local out, done = buffer.create(bytes), 0
		while done < bytes do
			local n, from = (offset + done) // size + 1, (offset + done) % size
			local take = math.min(size - from, bytes - done)
			buffer.copy(out, done, get(n), from, take)
			done += take
		end
		if seen then seen(bytes) end
		return out, 0
	end
end
return Store
