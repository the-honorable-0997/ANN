# random messy code for ANDNOT using MCP neuron

def mcp(x1,x2):
    w1=1
    w2=-1
    t=1   # threshold

    s=(x1*w1)+(x2*w2)

    if s>=t:
        return 1
    else:
        return 0

inputs=[(0,0),(0,1),(1,0),(1,1)]

for i in inputs:
    x1=i[0]
    x2=i[1]
    out=mcp(x1,x2)
    print("input:",x1,x2," output:",out)