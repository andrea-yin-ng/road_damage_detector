Checkpoint chosen per run by best val F1 (its own val-chosen score threshold); test numbers are for that checkpoint only.

| Run | Checkpoint | Val F1 | mAP@[.5:.95] | AP50 | F1@0.5 | D00 AP50 | D10 AP50 | D20 AP50 | D40 AP50 | False alarms / image |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 Baseline | last | 0.469 | 0.141 | 0.362 | 0.446 | 0.373 | 0.274 | 0.520 | 0.279 | 0.302 |
| 2 + Strip | last | 0.491 | 0.141 | 0.369 | 0.452 | 0.373 | 0.282 | 0.529 | 0.291 | 0.329 |
| 3 + Empty roads | 6000 | 0.486 | 0.148 | 0.381 | 0.446 | 0.401 | 0.280 | 0.538 | 0.304 | 0.131 |
| 4 + Rare sampling | last | 0.471 | 0.139 | 0.354 | 0.428 | 0.345 | 0.236 | 0.526 | 0.308 | 0.337 |
| 5 All three | last | 0.488 | 0.145 | 0.374 | 0.453 | 0.375 | 0.273 | 0.528 | 0.318 | 0.123 |

Val F1 of every checkpoint:

| Run | step 3000 | step 6000 | last (9000) |
|---|---|---|---|
| 1 Baseline | 0.4277 | 0.4337 | 0.4687 |
| 2 + Strip | 0.4137 | 0.4616 | 0.4913 |
| 3 + Empty roads | 0.3976 | 0.4863 | 0.4826 |
| 4 + Rare sampling | 0.4267 | 0.4664 | 0.4709 |
| 5 All three | 0.4036 | 0.4766 | 0.4877 |
