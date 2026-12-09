import json
with open("cs1503_p13_eeg_ssm.ipynb", encoding="utf-8") as f:
    nb = json.load(f)
print("nbformat:", nb["nbformat"], nb["nbformat_minor"])
print("Total cells:", len(nb["cells"]))
print()
for i, c in enumerate(nb["cells"]):
    ct = c["cell_type"]
    src = c["source"]
    snippet = src[:80].replace("\n", " ")
    print(f"  [{i:02d}] {ct:8s}  {snippet}")
