from fast import *; from prompts import PROMPTS
o={}
for n in PROMPTS:
    q="What is your name?"
    sy,sh=PROMPTS[n]; b=talk(sy,sh); full_=talk(sy,sh,q); r=write(b,[full_[len(b):]],14)[0]
    o[n]={"base":len(b),"rest":full_[len(b):],"want":r[0],"steps":14,"stop":man.get("stop",-1)}; print(n,dec(r[0]).replace("\n"," ; "))
json.dump(o,open(ROOT+"/build/ref/prompts.json","w"))
