# For Shephali

A bouquet, grown from points of light: pink lilies, blush roses, and white shephali flowers with their saffron hearts.

**See it here: https://anupdhoble.github.io/Bouquet/**

Drag to turn it, pinch or scroll to look closer, and tap to let the blossoms fall.

## Why these flowers

Shephali is one of the Bengali names for the night-flowering jasmine, *Nyctanthes arbor-tristis*, also called parijat or shiuli. Its white, orange-hearted flowers open at dusk and fall by morning.

## How it works

There are no photos or 3D models here. Every petal is an equation, covered in points, and lit once from 170 directions.

| File | What it does |
| --- | --- |
| `docs/index.html` | The live page: plain WebGL, no libraries |
| `docs/bouquet.bin` | 339,999 points, 16 bytes each |
| `source/for_shephali.py` | The flowers, paper, ribbon and butterflies, as maths |
| `source/engine.py` | Lighting and the point renderer |
| `source/film.py` | The 18-second film: camera, code panel, falling blossoms, her name |
| `source/music.py` | The music, written and played in code |
| `source/web_export.py` | Packs the bouquet for the page |

Every push to `main` publishes the `docs` folder to GitHub Pages.

To make the film yourself you need Python with `numpy`, `scipy`, `numba`, `opencv-python`, `pillow` and `pygments`, plus `ffmpeg`:

```
cd source
python for_shephali.py
```

The font paths at the top of `film.py` are for Linux, so change them if yours live somewhere else.

## Credits

- The idea of a bouquet drawn from code came from a reel by halilcolak.dev.
- The rose is based on a widely shared parametric rose equation. The rest of the bouquet, the code and the music were made for this.
- The caption is set in Lora, under the SIL Open Font License.
