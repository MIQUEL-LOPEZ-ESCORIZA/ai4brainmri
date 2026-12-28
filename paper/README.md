# Paper source

LaTeX source of the manuscript (Springer Nature `sn-jnl` template, `sn-nature` style) prepared for *Scientific Reports*.

* Clean submission source: `sn-article-clean.tex`; marked revision source: `sn-article.tex`
  (bibliography: `sn-bibliography.bib`, figures in `figures/`).
* **Revision highlighting.** Changes made for the Scientific Reports resubmission are marked in the revision PDF:
  blue = added text (`\rev{}`), red strikethrough = removed text (`\revdel{}`), magenta = notes for the authors (`\revnote{}`).
  The clean source contains the accepted text without revision markup.
  The commit "Add paper source as submitted to npj Digital Medicine" holds the original version, so `git diff` against it shows every change.
* **Overleaf.** Import the GitHub repository and select `paper/sn-article-clean.tex` for the clean
  manuscript or `paper/sn-article.tex` for the marked revision.
  The `latexmkrc` at the repository root makes the class, bibliography style and figures in `paper/` visible to the compiler.

To rebuild the clean standalone manuscript, clean standalone supplement (with its own references), and marked equivalents, run:

```bash
python paper/build_submission.py --output ../scientific-reports-submission-final --archive ../scientific-reports-submission.zip
```
