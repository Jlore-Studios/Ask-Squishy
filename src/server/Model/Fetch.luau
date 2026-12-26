--!strict
-- Brings the model in from its private assets, a few at a time. The pieces appear in the returned
-- folder as they arrive; the readers wait for the ones they need.
local AssetService = game:GetService("AssetService")
local Fetch = {}

function Fetch.start(ids: { number }, piece: number, failed: (string) -> ()): Folder
	local folder = Instance.new("Folder")
	folder.Name = "Weights"
	folder:SetAttribute("Piece", piece)
	folder.Parent = game:GetService("ServerStorage")
	local nextPart = 0
	local function work()
		while nextPart < #ids do
			nextPart += 1
			local part = nextPart
			local ok, model
			for try = 1, 5 do
				ok, model = pcall(function() return (AssetService :: any):LoadAssetAsync(ids[part]) end)
				if ok then break end
				warn("[Fetch] part", part, "try", try, model)
				task.wait(try * 2)
			end
			if not ok then failed(`part {part}: {model}`); return end
			for _, holder in model:GetChildren() do
				for _, v in holder:GetChildren() do v.Parent = folder end
			end
			model:Destroy()
			folder:SetAttribute("Parts", (folder:GetAttribute("Parts") or 0) + 1)
		end
	end
	for _ = 1, 4 do task.spawn(work) end
	return folder
end
return Fetch
