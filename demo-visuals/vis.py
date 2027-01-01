import py3Dmol

with open("1LYZ.pdb", "r") as f:
    pdb_data = f.read()

viewer = py3Dmol.view(width=1000, height=700)

viewer.addModel(pdb_data, "pdb")
viewer.setStyle({"cartoon": {"color": "spectrum"}})
viewer.zoomTo()

html = viewer._make_html()

with open("protein_viewer.html", "w") as f:

    f.write(html)