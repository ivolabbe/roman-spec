# Examples

Two small runs on public data, from the archive to spectra with redshifts. Each folder holds the whole configuration
(`romanspec.yaml`), the list of products to download (`files.txt`) and a README with the commands and the numbers to expect.

| folder | what | download |
|---|---|---|
| [`grism_one_source`](grism_one_source) | one emission-line galaxy at z = 0.88 in four grism images of Abell 3128 | 901 MB |
| [`prism_small_area`](prism_small_area) | every source brighter than 22 mag within 60 arcsec, in four prism images of COSMOS | 895 MB |

The same four commands run both:

```bash
python ../fetch_mast.py files.txt                               # images to l2/, catalogs of the archive to catalogs/
romanspec catalog catalogs/*_cat.parquet --out catalog.fits     # the source catalog of the field (needs pyarrow)
romanspec run demo --plan                                       # the six steps, their state and the command of each
romanspec run demo                                              # all steps; a second call goes on after the last step that finished
```

`fetch_mast.py` needs only Python 3.9 and its standard library. Step 2 (`fetch`) of a run needs the internet, for the Gaia stars and
the response file of the prism. On a cluster whose compute nodes have none, run `romanspec run demo --to fetch` where the internet is,
and `romanspec run demo` in a job.

Both examples were run on 4 cores of one node: the grism example takes about 2 min and 7.2 GB of memory, the prism example about 1 min.
