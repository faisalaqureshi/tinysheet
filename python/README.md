# tinysheet for Python

Same model and output as the TypeScript package. Needs Python 3.9+ and numpy, plus openpyxl for .xlsx files.

```sh
cd python
python -m tinysheet report.csv
```

```python
import tinysheet
tinysheet.read("report.csv")["tables"][0]["rows"]
```
