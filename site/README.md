# llama.blood website

The website for [llama.blood](https://github.com/Heman10x-NGU/llama.blood). It is plain HTML, CSS, and JavaScript, built with Vite. It needs Node 22 or later.

## Preview

```bash
cd site
npm ci
npm run dev       # live editing
npm run build     # writes site/dist
npm run preview   # serves the built page
```

## Deploy to GitHub Pages

Every path in the build is relative, so `dist/` works at `https://heman10x-ngu.github.io/llama.blood/` and at any other address. If you use a different address, change `SITE` in `scripts/pages.mjs`.

1. In the repository, open Settings, then Pages, and set Source to GitHub Actions.
2. Save this file as `.github/workflows/pages.yml` at the root of the repository.
3. Push to `main`.

```yaml
name: Deploy site
on:
  push:
    branches: [main]
    paths: [site/**, bench/results/**, .github/workflows/pages.yml]
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
          cache: npm
          cache-dependency-path: site/package-lock.json
      - run: npm ci
        working-directory: site
      - run: npm run build
        working-directory: site
      - uses: actions/upload-pages-artifact@v3
        with:
          path: site/dist
      - id: deployment
        uses: actions/deploy-pages@v4
```

## Where things are

- `index.html` is the home page and `agents.html` is the Agents page. The other pages are small shells, and their text is in `content/*.md`. `content/faq.md` fills the questions on the home page.
- `content/meta.json` lists every page with its title and description. To add a page, add it there, copy `docs.html` to the new name, and write `content/<name>.md`. Menus are at the top of `scripts/pages.mjs`.
- `scripts/pages.mjs` adds the head, header, and footer to every page and turns the Markdown into HTML.
- `scripts/bench.mjs` reads `../bench/results/*.json` and makes every benchmark table and the home page speeds. Rebuild the site after those files change. Sentences that quote a number in `content/` need a manual check.
- `src/run.json` is a recorded run of `llama-blood-server` on a MacBook Air M4 with Llama 3.1 8B Q4_K_M (26 December 2026): eight questions about `src/chat.blood`, sent together, after the server had read the file once. Each entry holds the milliseconds since the start and the text that arrived.
- `src/flow.js` draws the name, the vein, and the speed streams on 2D canvas. `src/home.js` and `src/agents.js` run those two pages, `src/cache.js` runs the restart timer on both, `src/ui.js` holds the controls they share, and `src/page.js` runs the menu and copy buttons everywhere.
- The terminal output in `src/home.js` is excerpted from real sessions on a MacBook Air M4 with llama.blood 1.0.0.
- `previous/`, `reference/`, and `.work/` are ignored by Git.

## Reduced motion

When the system asks for reduced motion, every drawing is one still frame, and the recorded run and the cache timer show their final state.
