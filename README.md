# Your year, but cooler

An experiment by Dmitry Shamis at [The Creative Brand](https://thecreativebrand.io)

Turn a company's year into abstract art in its own color. Every picture comes from two years of numbers, and no two companies get the same one.

![Nvidia's fiscal 2024 in Ether, Burst and Strokes](gallery/nvidia-2024-three.jpg)

Watch a year play out: [Nvidia bursting](gallery/nvidia-2024-ether.mp4), [Peloton's light draining away](gallery/peloton-2022-ether.mp4).

## Your numbers stay with you

You don't need to be a public company, and you never have to share your numbers. The web page draws the art inside your browser. There is no server, no account and no tracking, and the page carries a rule that makes your browser block it from sending data to anyone. It downloads Python from a public library site (jsDelivr) the first time, and that's the only outside connection.

Only ratios matter: this quarter against the same quarter last year, and profit against sales. If you'd rather not type real amounts, multiply everything except customers by any one number. The story comes out the same, in a different variation.

The picture never shows amounts, but it does show whether the year was good or bad. Keep that in mind before you post it.

## What you need

| | |
|---|---|
| **Sales** | eight quarters: the year to draw, and the year before |
| **Net profit** | the same eight quarters; losses are negative |
| **Gross profit** | optional; left blank, it counts as half of sales |
| **Customers** | optional; at the end of each year |
| **Your color** | a code such as `76B900` |

Only have yearly totals? Two years are enough. Choose "Yearly totals only" on the page, or give your file a `year` column and one row a year:

```
year,revenue,net_income
2024,1000,60
2025,1300,95
```

The four quarters then count as alike, so the picture shows how the year went but not how it unfolded.

## Three styles

| | Strokes | Burst | Ether |
|---|---|---|---|
| **What it is** | one line, four brushstrokes | a crowd in motion | glowing gas behind folded glass |
| **Growth** | bigger strokes that climb | longer, faster surges | the gas bursts further out |
| **Profit** | lighter paint | lighter marks | hotter light |
| **Loss** | the line falls and the paint runs dry | part of the crowd blows away | the light drains to one last thread |
| **Cost of sales** | black along one edge | dark marks | dust that hides the light |
| **Customers** | how wide the line swings | how many marks | how much gas |

The rest, such as the texture and which way a surge turns, isn't data. It is seeded by the numbers, so the same numbers and color always give the same picture.

## Run it on your own computer

You need [Python](https://www.python.org/downloads/) 3.10 or newer.

```
pip install -r requirements.txt
python -m http.server
```

Then open http://localhost:8000. Or skip the page: fill in `template.csv` and run

```
python art.py template.csv --color 7A4FE0
python art.py template.csv --color 7A4FE0 --style ether --width 4000
python art.py template.csv --color 7A4FE0 --style ether --film
```

`--film` makes a 12-second film of the year playing out and ending on the picture. It needs [ffmpeg](https://ffmpeg.org), takes ten minutes or more, and works for Ether only so far.

## Put the page online

Everything is plain files, so any static host works. On GitHub: Settings → Pages → Deploy from a branch → `main`.

## Make your own style

A style is one file in `styles/` with one function, `draw(d, brand, seed, W)`, that returns a square picture as numbers from 0 to 1. `d` holds the year, `brand` the color, `seed` feeds `np.random.default_rng` and `W` is the width in pixels. Add it to `STYLES` in `art.py`. For the web page, also add the file to `FILES` in `index.html`, a choice to its style list, and a picture of each example year to `gallery/`. Run `python -m unittest` before you share it.

## About the examples

The twelve years in `companies/` come from public quarterly reports. Some things to know before you reuse them:

- "Customers" is whatever each company counts: subscribers, members, active buyers. For Apple it is devices sold. For Amazon it is Prime members, at approximate dates. For Starbucks it is US rewards members.
- Some brand colors are approximate.
- Company names and colors belong to their owners, who have nothing to do with this project. Nothing here is financial advice.

## License

[MIT](LICENSE)

The code is free to use, but the logo, the handwriting and the arrow in `brand/` belong to The Creative Brand. Swap in your own if you make a copy. The two typefaces there, League Spartan and Newsreader, have their own open license (`brand/OFL.txt`).
