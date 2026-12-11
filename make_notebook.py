import nbformat as nbf, re
src = open("pipeline.py", encoding="utf-8").read()
cells = []
for block in re.split(r"(?m)^(?=# %%)", src):
    if not block.strip():
        continue
    head, _, body = block.partition("\n")
    if "[markdown]" in head:
        cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] for l in body.strip().splitlines())))
    else:
        title = head[4:].strip()
        if title:
            cells.append(nbf.v4.new_markdown_cell("## " + title))
        code = body.strip().replace("; plt.close(fig)", "; plt.show()").replace("plt.close(fig)", "plt.show()")
        cells.append(nbf.v4.new_code_cell(code))
nbf.write(nbf.v4.new_notebook(cells=cells), "sujet7.ipynb")
