# Human labels

Hand-made labels live here and are committed to git. Only a person may set
`human_checked` to `true`.

## Passage labels

| Label | Meaning | Used as |
|---|---|---|
| `positive` | Right operation and contains evidence that answers the question | Positive |
| `op_negative` | Same topic, wrong operation | Operation negative |
| `support_negative` | Right operation, but no evidence that answers the question | Support negative |
| `partial` | Useful piece of a multi-passage answer | **Never a negative** |
| `irrelevant` | Different topic | Generic negative |
| `unsure` | Cannot decide | Excluded |

If a passage has both the wrong operation and no support, label it `op_negative`.

## Question operations

`address`, `broaden`, `specify`, or `other`.
