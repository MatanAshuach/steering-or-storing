# C57 results: transplants into real GSM8K medication questions (descriptive)

## gpt2

Accuracy Q 0.963, E 0.667; both correct 72; receivers with donors 64 (child dose 4). Same-donor stay (das) 0.83.

| arm | compose [95% CI] | copy | stay |
|---|---|---|---|
| das | 0.641 [0.55, 0.72] | 0.008 | 0.133 |
| atk | 0.605 [0.52, 0.69] | 0.008 | 0.172 |
| rand | 0.000 [0.00, 0.00] | 0.000 | 1.000 |
| full | 0.707 [0.63, 0.78] | 0.008 | 0.074 |

Figure example: 52 qualifying receivers (2 child); chosen 334395 (das compose 1.00).
- Receiver: A nurse needs to provide a child with some syrup, and she knows that she cannot give the same amount as she would to an adult. The instructions say that for every kilogram of the child's weight, 7 ml of syrup should be given. The child weighs 20 kilograms and the full dose has to be handed in 4 equal servings. How many ml will each part of the dose be? (answer 35; value 140 -> 80, answer 20)
- Donor (96326-E): Terry drives at a speed of 40 miles per hour. He drives daily forth and back from his home to his workplace which is 40 miles away from his home. How many hours does Terry spend driving from home to the workplace and then back? (value 80, answer 2)
- Predictions: {'das': '20', 'atk': '20', 'rand0': '35', 'rand1': '35', 'rand2': '35', 'rand3': '35', 'rand4': '35', 'full': '20'}

## codi

Accuracy Q 0.880, E 0.676; both correct 72; receivers with donors 64 (child dose 4). Same-donor stay (das) 0.73.

| arm | compose [95% CI] | copy | stay |
|---|---|---|---|
| das | 0.172 [0.11, 0.25] | 0.008 | 0.492 |
| atk | 0.035 [0.01, 0.07] | 0.004 | 0.801 |
| rand | 0.000 [0.00, 0.00] | 0.000 | 1.000 |
| full | 0.098 [0.05, 0.15] | 0.000 | 0.680 |

## llama

Accuracy Q 0.926, E 0.565; both correct 60; receivers with donors 50 (child dose 4). Same-donor stay (das) 0.91.

| arm | compose [95% CI] | copy | stay |
|---|---|---|---|
| das | 0.135 [0.07, 0.21] | 0.005 | 0.735 |
| atk | 0.025 [0.00, 0.07] | 0.000 | 0.965 |
| rand | 0.000 [0.00, 0.00] | 0.000 | 1.000 |
| full | 0.115 [0.05, 0.19] | 0.000 | 0.750 |
