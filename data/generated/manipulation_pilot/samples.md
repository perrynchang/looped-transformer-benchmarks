# Manipulation examples

One training example per task. Both formats use the same underlying question.
Only the selected format's prompt is provided at evaluation. Its completion is a target, not input.

## birth_month_even

Was Logan Oscar Curtis born in an even-numbered month?

**Direct target:** Yes.

**Worked target:**

```text
Logan Oscar Curtis was born in April (month 4). 4 is even.
Answer: Yes.
```

## birth_month_mod6

What is Logan Oscar Curtis's birth month number modulo 6?

**Direct target:** 4.

**Worked target:**

```text
Logan Oscar Curtis was born in April (month 4). 4 modulo 6 = 4.
Answer: 4.
```

## birth_month_number

What is Logan Oscar Curtis's birth month number, using January = 1 through December = 12?

**Direct target:** 4.

**Worked target:**

```text
Logan Oscar Curtis was born in April (month 4). The month number is 4.
Answer: 4.
```

## major_score_mod5

What is the score of Logan Oscar Curtis's major modulo 5?

**Direct target:** 3.

**Worked target:**

```text
Logan Oscar Curtis's major is Industrial Engineering (score 28). 28 modulo 5 = 3.
Answer: 3.
```

## major_score_mod20

What is the score of Logan Oscar Curtis's major modulo 20?

**Direct target:** 8.

**Worked target:**

```text
Logan Oscar Curtis's major is Industrial Engineering (score 28). 28 modulo 20 = 8.
Answer: 8.
```

## major_score

What is the score of Logan Oscar Curtis's major?

**Direct target:** 28.

**Worked target:**

```text
Logan Oscar Curtis's major is Industrial Engineering (score 28). The major score is 28.
Answer: 28.
```

## birth_month_later

Is Logan Oscar Curtis's birth month later in the calendar year than Aaron Nora Lewis's birth month?

**Direct target:** No.

**Worked target:**

```text
Logan Oscar Curtis was born in April (month 4). Aaron Nora Lewis was born in May (month 5). 4 <= 5.
Answer: No.
```

## birth_month_difference

What is Logan Oscar Curtis's birth month number minus Aaron Nora Lewis's birth month number?

**Direct target:** -1.

**Worked target:**

```text
Logan Oscar Curtis was born in April (month 4). Aaron Nora Lewis was born in May (month 5). 4 - 5 = -1.
Answer: -1.
```

## major_score_greater

Is the score of Logan Oscar Curtis's major greater than the score of Aaron Nora Lewis's major?

**Direct target:** Yes.

**Worked target:**

```text
Logan Oscar Curtis's major is Industrial Engineering (score 28). Aaron Nora Lewis's major is Creative Writing (score 20). 28 > 20.
Answer: Yes.
```

## major_score_difference

What is the score of Logan Oscar Curtis's major minus the score of Aaron Nora Lewis's major?

**Direct target:** 8.

**Worked target:**

```text
Logan Oscar Curtis's major is Industrial Engineering (score 28). Aaron Nora Lewis's major is Creative Writing (score 20). 28 - 20 = 8.
Answer: 8.
```
