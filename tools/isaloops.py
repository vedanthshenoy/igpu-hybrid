import re, sys, collections
lines = open(sys.argv[1], encoding='utf-8', errors='ignore').read().split('\n')
ins = []  # (addr, op, text)
labels = {}
for l in lines:
    m = re.match(r'\s*(label_[0-9A-Fa-f]+):', l)
    if m: labels[m.group(1)] = len(ins); continue
    m = re.match(r'\s+([a-z_0-9]+)\s*(.*?)\s*//\s*([0-9A-F]+):', l)
    if m: ins.append((int(m.group(3), 16), m.group(1), m.group(2)))
loops = []
for i, (a, op, t) in enumerate(ins):
    if op.startswith('s_cbranch') or op == 's_branch':
        m = re.search(r'(label_[0-9A-Fa-f]+)', t)
        if m and m.group(1) in labels and labels[m.group(1)] <= i:
            loops.append((labels[m.group(1)], i))
for s, e in sorted(loops, key=lambda x: x[0] - x[1])[:4]:
    body = ins[s:e + 1]
    c = collections.Counter(op for _, op, _ in body)
    print(f'loop {s}-{e}: {len(body)} instructions')
    for op, n in c.most_common(22): print(f'   {n:4d} {op}')
