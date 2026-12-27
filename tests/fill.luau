-- How long does unpacking the weights take without machine code? Old and new in turns.
local H = require("./harness")
local source = H.Loader.source(H.man, H.file(), function() end)
local name = "layers.0.linear_attn.in_proj_qkv.weight"
H.Columns.matrix(source, "layers.3.self_attn.v_proj.weight", 0, 12)
for _ = 1, 2 do for _, k in { "Kernel", "Columns" } do
	local t = os.clock(); (H :: any)[k].matrix(source, name, 0, 128)
	print(k, string.format("%.1f ns a weight, %.0f s of one core for the model", (os.clock() - t) / (128 * 12 * 1024) * 1e9, (os.clock() - t) / (128 * 12 * 1024) * 565e6))
end end
print("columns faster here, ns a weight old and new:", H.Columns.faster(source, H.Kernel))
