# CelluloseForge Jupyter tutorial

Open `cellulose_forge_visualization.ipynb` in JupyterLab, Jupyter Notebook or
VS Code. Use a dedicated environment so the tutorial does not modify an
OpenFF, AmberTools or other production scientific environment.

For an online executable copy, open the notebook in
[Google Colab](https://colab.research.google.com/github/askforarun/cellulose-forge/blob/main/tutorials/jupyter/cellulose_forge_visualization.ipynb).
The first code cell installs CelluloseForge and `py3Dmol` only in Colab's
temporary runtime. GitHub's notebook preview is static and cannot run the
interactive 3Dmol.js viewer.

Create and register the environment on macOS with:

```bash
conda create -n cellulose-forge-notebook python=3.12 pip ipykernel -y

~/miniconda3/envs/cellulose-forge-notebook/bin/python \
  -m pip install cellulose-forge==1.6.0 py3Dmol jupyterlab

~/miniconda3/envs/cellulose-forge-notebook/bin/python \
  -m ipykernel install --user \
  --name cellulose-forge-notebook \
  --display-name "CelluloseForge Notebook"
```

Select **CelluloseForge Notebook** as the notebook kernel, then run the cells
from top to bottom to:

1. install CelluloseForge and `py3Dmol`;
2. build a finite cellulose I-beta `(110)` slab;
3. inspect its JSON build report; and
4. visualize the structure interactively.

Alternatively, activate the environment and start JupyterLab from this folder:

```bash
conda activate cellulose-forge-notebook
jupyter lab cellulose_forge_visualization.ipynb
```

The generated structure and report are written to `notebook_output/`, which is
ignored by Git.
