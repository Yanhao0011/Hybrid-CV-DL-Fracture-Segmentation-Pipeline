# How to upload this repository to GitHub

This folder is a ready-to-push GitHub repository. Two ways to upload.

---

## Option A — GitHub web upload (no command line)

1. Go to <https://github.com/new>; create a **new empty repository**
   (no README, no .gitignore, no license — they are already in this
   folder). Name suggestion:
   `fracture-segmentation` or `paper5-fracture-pipeline`.
2. On the empty-repo page click **"uploading an existing file"**.
3. Drag this entire folder's contents into the upload area.
   *Do not* include the outer `paper5_github/` folder itself —
   only its contents (README.md, LICENSE, *.py, etc.).
4. Commit message: `Initial commit: fracture-segmentation pipeline`.
5. Click **Commit changes**.

Done. The repo is live.

---

## Option B — Git command line (recommended; supports updates)

```bash
# 1) Open a terminal in this folder.
cd <path-to-this-folder>

# 2) Initialise git and make the first commit.
git init -b main
git add .
git commit -m "Initial commit: fracture-segmentation pipeline"

# 3) Create an empty repository on github.com (no README/license/.gitignore).
#    Copy the SSH or HTTPS URL it shows, e.g.:
#    git@github.com:<your-user>/fracture-segmentation.git
#    or
#    https://github.com/<your-user>/fracture-segmentation.git

# 4) Add the remote and push.
git remote add origin https://github.com/<your-user>/fracture-segmentation.git
git push -u origin main
```

For subsequent updates:

```bash
git add <files>
git commit -m "<concise change summary>"
git push
```

---

## After upload — recommended GitHub repo settings

1. **About box** (right sidebar): add a short description and
   topics such as `crack-segmentation`, `rock-mechanics`,
   `computer-vision`, `deep-learning`, `hybrid-segmentation`,
   `acoustic-emission`.
2. **Releases**: when the paper is accepted, tag a release `v1.0.0`
   and upload a Zenodo archive — Zenodo will mint a DOI; paste the
   DOI badge into the top of `README.md`.
3. **Citation**: GitHub will surface `CITATION.cff` automatically
   as a "Cite this repository" button.
4. **License**: `LICENSE` is MIT; GitHub will auto-detect and
   display "MIT License" in the sidebar.
5. **Issue templates** (optional): use the default templates GitHub
   provides on first issue creation.

---

## What is NOT in this repository, and why

This is a **code-only** release. The following are NOT bundled and
should be obtained separately:

- **Raw photographs** of rock specimens (large, often
  copyright-restricted): contact the corresponding author
  (`yanhaoning0011@gmail.com`) for a Zenodo dataset DOI.
- **Manual annotation masks** (`manual_crack_priors/`): released
  on Zenodo with the data.
- **Hybrid-Segmentor pretrained checkpoint**: download from the
  upstream repository OneDrive link (see `README.md` §3.2).
- **Mechanical and acoustic-emission raw data**: out of scope for
  this image-segmentation repository — released with the paper.

All of the above are excluded by `.gitignore` so an accidental
`git add .` will not commit them.

---

## Verifying the upload locally before pushing

```bash
# Sanity check: does the project import?
cd <path-to-this-folder>
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/Mac
pip install -r requirements.txt
python -c "import c1_fracture_pipeline; print('OK')"
```

If the import succeeds without errors, the repo is publishable.

---

## License note

The MIT license in this folder covers code authored here. If you
later vendor the Hybrid-Segmentor source (e.g. as
`external/Hybrid-Segmentor/`), preserve its original `LICENSE`
file in that subdirectory.
