# Put real datasets here.

**Already downloaded:** the Ott et al. Deceptive Opinion Spam corpus.

```
data/raw/chotipy.csv   # raw, 1600 rows: deceptive, hotel, polarity, source, text
data/raw/reviews.csv   # converted: text, label, hotel, category
```

Train with `py -m src.train --data data/raw/reviews.csv --group-by hotel`.

The loader (`src/data.py`) only needs two columns, and matches them
case-insensitively:

| column     | required | notes                                              |
|------------|----------|----------------------------------------------------|
| `text`     | yes      | the review body                                    |
| `label`    | yes      | `fake`/`deceptive`/`CG`/`1` or `genuine`/`truthful`/`OR`/`0` |
| `category` | no       | domain or product type, used for per-domain scores |

## Recommended datasets

1. **Ott et al., Deceptive Opinion Spam Corpus** (~1600 hotel reviews,
   50% deceptive, written by humans paid to lie; also has 400 truthful).
   - Search: "Deceptive Opinion Spam Corpus Ott" and request/download a copy.
   - Labels: `truthful` / `deceptive`. This is the most cited dataset for
     this exact task, so it's the safest choice for a report.
   - Splits are *by hotel* in the original paper - mention this, it matters.

2. **Salminen et al. fake reviews dataset (Kaggle)** - labelled `CG`
   (computer-generated), `OR` (original), `GT` (Google-translated).
   Good if you also want a "machine-written reviews" angle.

3. **Yelp / Amazon review dumps + filtered fake subset** - realistic scale,
   but noisy labels. Fine as a "generalisation" experiment, not as your
   main result.

## After downloading

Rename/copy to `data/raw/reviews.csv` with the columns above, then:

```powershell
py -m src.train --data data/raw/reviews.csv
```

Tip: keep `data/raw/` out of git (it's already in `.gitignore`) and record
the exact dataset version + row counts in your report.
