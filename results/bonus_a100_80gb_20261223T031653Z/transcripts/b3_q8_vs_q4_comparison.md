# Bonus 3: Q4_K_M vs Q8_0 Exact Output Comparison (temp=0.0, seed=42, --reasoning off)

## Q4_K_M
- Load: 8.14s | Peak VRAM: 20890 MiB | Peak RSS: 20121312 KiB
- Smoke (94.66 t/s): 17 × 23 = 391, and 391 is **not** prime since it is the product of 17 and 23.
- Reasoning (104.23 t/s): ## The Bat and Ball Problem

Let the ball cost **x**. Then the bat costs **x + $1.00**. Together:

x + (x + 1.00) = 1.10 → 2x = 0.10 → x = 0.05

**The ball costs $0.05.**

(The intuitive answer of $0.10 is wrong — if the ball were $0.10, the bat would be $1.10, making the total $1.20, not $1.10.)

## Q8_0
- Load: 15.31s | Peak VRAM: 36234 MiB | Peak RSS: 37035260 KiB
- Smoke (96.1 t/s): 17 × 23 = 391, and 391 is not prime since it is the product of 17 and 23.
- Reasoning (105.85 t/s): ## The Bat and Ball Problem

Let the ball cost **x**. Then the bat costs **x + $1.00**. Together they cost $1.10, so:

x + (x + 1.00) = 1.10 → 2x = 0.10 → **x = $0.05**

**The ball costs $0.05** (and the bat costs $1.05).

> ⚠️ Most people intuitively answer $0.10, but that would make the bat $1.10 — a $1.00 difference would then be wrong (the total would be $1.20).
