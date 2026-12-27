# Training data and third-party work

No source dataset is included in this repository. The model was trained on:

| Source | Used for | Terms stated by the source |
|---|---|---|
| [Strudel](https://github.com/lanchiang/strudel) annotated files (SAUS, CIUS, DeEx) | Labelled sheets | Repository: Apache 2.0. The underlying spreadsheets come from third parties |
| [Rdatasets](https://github.com/vincentarelbundock/Rdatasets) | Tables turned into generated sheets | Repository: GPL-3. Individual datasets carry their own terms |
| [public_salaries_data](https://github.com/soodoku/public_salaries_data) | Tables turned into generated sheets | Data: MIT, per its README |

Used only for testing: Troy (from the Strudel repository) and [FiveThirtyEight data](https://github.com/fivethirtyeight/data).

Whether a dataset's license reaches a model trained on it is not settled law. If that matters for your use, get advice or retrain on data whose terms you have checked.

The salary files are public records that include people's names. The model stores numeric weights and hashed-word vectors. It does not store the text of any row.

The optional Excel support uses `read-excel-file` (MIT).
