--!native
--!optimize 2
local A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
local two = buffer.create(8192)
for i = 0, 4095 do buffer.writeu8(two, i * 2, string.byte(A, i // 64 + 1)); buffer.writeu8(two, i * 2 + 1, string.byte(A, i % 64 + 1)) end
return function(b: buffer, at: number, n: number): string
	local out, o = buffer.create(math.ceil(n / 3) * 4), 0
	for i = at, at + n - 1, 3 do
		local x = buffer.readu8(b, i) * 65536 + (if i + 1 < at + n then buffer.readu8(b, i + 1) * 256 else 0) + (if i + 2 < at + n then buffer.readu8(b, i + 2) else 0)
		buffer.writeu16(out, o, buffer.readu16(two, x // 4096 * 2)); buffer.writeu16(out, o + 2, buffer.readu16(two, x % 4096 * 2)); o += 4
	end
	local extra = (3 - n % 3) % 3
	if extra > 0 then buffer.fill(out, o - extra, 61, extra) end
	return buffer.tostring(out)
end
