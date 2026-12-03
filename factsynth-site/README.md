# FactSynth paper website

A self-contained static project page for the AAAI 2027 paper **Exposing the Provenance-as-Falsity Shortcut in Fake News Video Detection via Claim-Preserving T2V Regeneration**.

## Local preview

Open `index.html` directly in a browser. The page requires no build process, package manager, or external dependencies. Its content and illustrations also work without JavaScript.

For an optional HTTP preview, run from this directory:

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000 in a browser.

## Files

- `index.html`: the author information, the authors' supplied TL;DR, Overview, Method, Key Findings, and a closing BibTeX reference.
- `styles.css`: responsive visual design.
- `robots.css`: the paired robots near the end of the article and their brief CSS animations.
- `robots.js`: starts the greeting once when the robots first enter the viewport.
- `assets/figures/`: the supplied figure PDFs and web-ready PNGs.
- `assets/mascots/`: transparent Editor and Producer images extracted from the paper's original vector artwork.
- `.nojekyll`: permits direct static hosting on GitHub Pages.

## Content review

The page uses the author order, affiliations, and website copy supplied by the authors. Only the corresponding author's email is displayed. Department names are written in full, with the Hong Kong Baptist University affiliations grouped together.

Figures 1, 3, and 5 are rendered directly as static images. Figures have no link or click interaction. The statistics figure is intentionally omitted. The supplied copy emphasizes the provenance shortcut, model-family differences, and the effect of AI disclosure.

The decorative robots use the exact Editor and Producer vector paths from the original ANCHOR figure, rendered with transparency. They were not redrawn or generated. On every screen, they form a centered pair after Key Findings and before BibTeX. A gentle greeting runs once for less than five seconds when they first scroll into view, then stops. Phones use smaller artwork. Reduced-motion settings, disabled JavaScript, and browsers without IntersectionObserver keep the robots visible and static. Decorations ignore clicks and are hidden from assistive technology; print layouts omit them.

Full Paper and Code & Dataset are visible placeholders with disabled, unset destinations. Full Paper displays a document icon; Code & Dataset displays a GitHub icon. When public destinations are ready, replace the corresponding disabled button with an anchor to the confirmed URL. No manuscript PDF is included in this website bundle. BibTeX at the bottom contains the confirmed title, author order, venue, and year without an invented DOI or arXiv identifier.

## GitHub Pages

Copy the contents of this directory into the chosen repository's Pages root. All local asset paths are relative, supporting either a user site or a project subdirectory. Enable Pages using the repository's selected publishing source when ready. No deployment has been performed by this local project.

Update publication metadata and resource links before release. Figures and research content remain the authors' materials. The page uses an independently implemented blog-style reading layout with near-black text on white. It has no attribution footer.
