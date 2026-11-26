# Releasing a version to Zenodo

Zenodo holds the citable versions of this work, and this repository is their live backup. Uploads are manual. Every Zenodo version must have a git tag with the same name, holding the same files.

## Choosing the version number

| Change | Bump | Example |
|---|---|---|
| Reported numbers or claims change (retrained models, new protocol, corrected bug that moves a result) | **major** (`2.0.0`) | erratum-level revision |
| New analysis or outputs added; reported numbers unchanged | **minor** (`1.1.0`) | kinematics catalogue, more seeds |
| Documentation or code fixes that change no output | **patch** (`1.0.1`) | typo, refactor with identical metrics |

Every version, whatever its significance, gets a Zenodo version and a changelog entry.

## Steps

1. **Freeze the results.**
   - Every run behind the version is committed under `r2a_runs/`.
   - The README numbers match those JSON records.
   - For a patch, rerun one seed and confirm the metrics are identical to the stored record.
2. **Reserve the DOI (recommended).**
   - In Zenodo, start the upload: **New upload** for the first version, or **New version** on the existing record.
   - Reserve the DOI on the draft.
   - This lets the archived files carry their own DOI.
3. **Update the metadata and commit it.**
   - `CHANGELOG.md`: rename `[Unreleased]` to the version, add the date, significance and reserved DOI. For the first version, also add the concept DOI.
   - `CITATION.cff`: add `version`, `date-released` and `doi`.
   - `README.md`: add the DOI to the status line.
4. **Tag and push.**
   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z: <one-line summary>"
   git push origin master vX.Y.Z
   ```
5. **Build the archive from the tag**, so it contains exactly the tagged files:
   ```bash
   git archive --format=zip --prefix=H-I-Auto-Hunt-vX.Y.Z/ -o H-I-Auto-Hunt-vX.Y.Z.zip vX.Y.Z
   ```
6. **Upload to Zenodo.**
   - **Files:** the zip, plus anything that is not in git, such as the research-note PDF.
   - **Metadata:** resource type "Software" (or "Dataset" if data products are added); title; authors; version `X.Y.Z`; MIT licence; a short description.
   - **Related identifiers:**
     - the GitHub tag URL, `https://github.com/astrophile73/H-I-Auto-Hunt/tree/vX.Y.Z`;
     - the MALS DR3 paper (Gupta et al. 2025), as "references";
     - once published, the research note's DOI.
   - Publish.
7. **Cite the matching version.** The research note cites the **version DOI** whose numbers it reports. It may also give the concept DOI, which always resolves to the latest version.

## Revisions after publication

- Add a changelog entry that states what changed and whether any number in the published note is affected.
- If a reported number changes, it is a major version. Say in the entry, and in the Zenodo description, which numbers in the note it supersedes.
