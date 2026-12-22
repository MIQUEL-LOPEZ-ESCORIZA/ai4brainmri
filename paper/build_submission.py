"""Build separate manuscript and Supplementary Information files for journal upload.

The repository keeps one combined LaTeX master so that numbering and citations cannot drift.
This script derives standalone clean/marked manuscript and supplement sources, compiles them, and
creates a submission ZIP. Supplementary cross-references in the standalone manuscript are frozen
to the numbers assigned by the combined master.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import zipfile
from pathlib import Path


PAPER_DIR = Path(__file__).resolve().parent

# Numbers assigned by the combined master. Keep this map synchronized with a successful compile
# of sn-article-clean.tex whenever Supplementary sections, figures, or tables are reordered.
SUPPLEMENTARY_REFS = {
    "ablation_study": "C.3",
    "fig:seg_decoder": "C1",
    "sec:additional_model_training_details": "C",
    "sec:anatomical_segmentation_workflow": "A.8",
    "sec:datasets": "A",
    "sec:label_encoding": "B.2",
    "sec:lr_vs_rf": "B.1",
    "sec:mae_additional": "C.1",
    "sec:preliminary_analysis": "B.3",
    "sec:pretraining_data": "A.3",
    "sec:seg_architecture": "C.2",
    "sec_app:acknowledgement": "A.2",
    "sec_app:image_data_harmonization": "A.6",
    "tab:anatomical_features": "A4",
    "tab:data_access": "A1",
    "tab:healthy_aging_results": "C11",
    "tab:related_work": "D12",
    "tab:sc_LoRA_classification": "C10",
}


def freeze_supplementary_refs(text: str) -> str:
    for label, number in SUPPLEMENTARY_REFS.items():
        text = text.replace(rf"\ref{{{label}}}", number)
    return text


def standalone_manuscript(master: str) -> str:
    if r"\backmatter" not in master:
        raise ValueError("Combined master has no \\backmatter marker")
    main = master.split(r"\backmatter", 1)[0].rstrip()
    return freeze_supplementary_refs(main) + "\n\n\\end{document}\n"


def bibliography_labels(bbl: str) -> str:
    keys = re.findall(r"\\bibitem(?:\[[^]]*\])?\{([^}]+)\}", bbl)
    if not keys:
        raise ValueError("No \\bibitem entries found in the clean .bbl file")
    definitions = [rf"\bibcite{{{key}}}{{{{{index}}}{{}}{{{{}}}}{{{{}}}}}}" for index, key in enumerate(keys, 1)]
    return "\\makeatletter\n" + "\n".join(definitions) + "\n\\makeatother\n"


def standalone_supplement(master: str, bib_labels: str) -> str:
    begin_document = r"\begin{document}"
    begin_appendices = r"\begin{appendices}"
    end_appendices = r"\end{appendices}"
    if begin_document not in master or begin_appendices not in master or end_appendices not in master:
        raise ValueError("Combined master is missing a document or appendices marker")

    preamble = master.split(begin_document, 1)[0].rstrip()
    body = master.split(begin_appendices, 1)[1].split(end_appendices, 1)[0]
    body = r"\renewcommand{\appendixname}{Supplementary Section}" + "\n" + begin_appendices + body + end_appendices
    # The supplement cites one main-text figure; keep its main-manuscript number explicit.
    body = body.replace(r"\ref{fig:ASP}", "4")
    heading = r"""
\begin{center}
{\Large\bfseries Supplementary Information}\par
\vspace{0.8em}
{\large Comparative Study of Anatomical and Learned Features in AI Models for Structural Brain MRI}\par
\vspace{0.5em}
Boyang Yu, Miquel Lopez Escoriza, Long Chen, Arjun V. Masurkar, Narges Razavian, and Carlos Fernandez-Granda
\end{center}
\vspace{1em}
"""
    return (
        preamble
        + "\n"
        + begin_document
        + "\n"
        + heading.strip()
        + "\n"
        + bib_labels
        + body
        + "\n\\end{document}\n"
    )


def compile_tex(source_dir: Path, filename: str) -> Path:
    subprocess.run(
        ["tectonic", "--keep-logs", "--keep-intermediates", filename],
        cwd=source_dir,
        check=True,
    )
    pdf = source_dir / Path(filename).with_suffix(".pdf")
    if not pdf.exists():
        raise RuntimeError(f"Tectonic did not create {pdf}")
    return pdf


def write_readme(output: Path) -> None:
    (output / "README.txt").write_text(
        """SCIENTIFIC REPORTS REVISION PACKAGE

Journal-facing files
--------------------
- Manuscript_clean.pdf: clean manuscript.
- Supplementary_Information.pdf: clean Supplementary Information.

Internal/revision files
-----------------------
- internal/Manuscript_marked.pdf: manuscript with revision highlighting.
- internal/Supplementary_Information_marked.pdf: Supplementary Information with revision highlighting.

Editable source
---------------
- source/Manuscript_clean.tex and source/Supplementary_Information.tex: standalone clean sources.
- source/Manuscript_marked.tex and source/Supplementary_Information_marked.tex: marked sources.
- source/combined-master/: reproducible combined clean and marked masters.
- source/sn-bibliography.bib, class/style files, generated .bbl files, and source/figures/.

IMPORTANT -- one deliberately unresolved item
----------------------------------------------
Figure 2 reports the epilepsy ASP-LoRA AUROC as 0.7507. Its displayed error bar is still the
shifted full-finetuning interval and has not been replaced by the actual LoRA bootstrap interval.
This was deliberately left unchanged. A TODO is retained beside the Figure 2 caption in the
marked combined master. Resolve this before treating the package as fully submission-ready.

No new experiments were run and no reported point estimates were changed in this revision.
""",
        encoding="utf-8",
    )


def build(output: Path, archive: Path) -> None:
    source_dir = output / "source"
    internal_dir = output / "internal"
    combined_dir = source_dir / "combined-master"
    figures_dir = source_dir / "figures"
    for directory in (source_dir, internal_dir, combined_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    clean_master_path = PAPER_DIR / "sn-article-clean.tex"
    marked_master_path = PAPER_DIR / "sn-article.tex"
    clean_master = clean_master_path.read_text(encoding="utf-8")
    marked_master = marked_master_path.read_text(encoding="utf-8")

    # Ensure the bibliography is current; it also supplies stable citation numbers to the SI.
    subprocess.run(
        ["tectonic", "--keep-logs", "--keep-intermediates", clean_master_path.name],
        cwd=PAPER_DIR,
        check=True,
    )
    clean_bbl_path = PAPER_DIR / "sn-article-clean.bbl"
    bib_labels = bibliography_labels(clean_bbl_path.read_text(encoding="utf-8"))

    generated_sources = {
        "Manuscript_clean.tex": standalone_manuscript(clean_master),
        "Manuscript_marked.tex": standalone_manuscript(marked_master),
        "Supplementary_Information.tex": standalone_supplement(clean_master, bib_labels),
        "Supplementary_Information_marked.tex": standalone_supplement(marked_master, bib_labels),
    }
    for filename, contents in generated_sources.items():
        (source_dir / filename).write_text(contents, encoding="utf-8")

    for filename in ("sn-bibliography.bib", "sn-jnl.cls", "sn-nature.bst"):
        shutil.copy2(PAPER_DIR / filename, source_dir / filename)
    shutil.copy2(clean_master_path, combined_dir / clean_master_path.name)
    shutil.copy2(marked_master_path, combined_dir / marked_master_path.name)
    shutil.copy2(clean_bbl_path, combined_dir / clean_bbl_path.name)
    marked_bbl = PAPER_DIR / "sn-article.bbl"
    if marked_bbl.exists():
        shutil.copy2(marked_bbl, combined_dir / marked_bbl.name)
    for figure in (PAPER_DIR / "figures").iterdir():
        if figure.is_file():
            shutil.copy2(figure, figures_dir / figure.name)

    clean_pdf = compile_tex(source_dir, "Manuscript_clean.tex")
    marked_pdf = compile_tex(source_dir, "Manuscript_marked.tex")
    clean_si_pdf = compile_tex(source_dir, "Supplementary_Information.tex")
    marked_si_pdf = compile_tex(source_dir, "Supplementary_Information_marked.tex")
    shutil.copy2(clean_pdf, output / "Manuscript_clean.pdf")
    shutil.copy2(clean_si_pdf, output / "Supplementary_Information.pdf")
    shutil.copy2(marked_pdf, internal_dir / "Manuscript_marked.pdf")
    shutil.copy2(marked_si_pdf, internal_dir / "Supplementary_Information_marked.pdf")
    write_readme(output)

    # Keep useful .bbl files, but omit transient compiler state from the deliverable.
    for suffix in (".aux", ".blg", ".log", ".out", ".xdv", ".pdf"):
        for path in source_dir.glob(f"*{suffix}"):
            path.unlink()

    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                zf.write(path, Path(output.name) / path.relative_to(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Submission directory to create/update")
    parser.add_argument("--archive", type=Path, required=True, help="ZIP archive to create")
    args = parser.parse_args()
    build(args.output.resolve(), args.archive.resolve())


if __name__ == "__main__":
    main()
