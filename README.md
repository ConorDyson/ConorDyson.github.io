# ConorDyson.github.io

Personal website of Conor Dyson, served by GitHub Pages. Plain HTML and CSS, no build step.

- `index.html`: home (hero scene, research themes, bio, selected papers)
- `research.html`: themes, full publication list, code
- `about.html`: background, timeline, rugby, music and art
- `assets/site.css`: all styling (dusk blue with one warm light, Newsreader + Instrument Sans)
- `assets/emri.js`: the hero scene. A small body on a Kerr geodesic crosses the disc of a spinning black hole and sets off a flare each time, with the X-ray light curve and gravitational waveform underneath; "Throw in a star" adds a tidal disruption. The notes at the top say what is computed and what is schematic
- `assets/emri.webp`: a still of the scene, shown when JavaScript is off
- `assets/ConorDyson_CV.pdf`: CV (replace this file to update it)
- `assets/og-image.jpg`: preview image shown when the site is shared
- `sitemap.xml`, `robots.txt`: help search engines find the pages (update `lastmod` dates when pages change)

## Common edits

- **Add a paper:** in `research.html`, copy one `<li>…</li>` block inside `<ol class="papers">`, paste it at the top
  and change the year, title, authors and links. To feature it on the home page, do the same in `index.html`.
- **Update the CV:** upload a new PDF named `ConorDyson_CV.pdf` into `assets/`, replacing the old one.

GitHub Pages: Settings → Pages → Build and deployment → Source "Deploy from a branch", branch `main`, folder `/ (root)`.
