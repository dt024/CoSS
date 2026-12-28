# CoSS explained from zero

CoSS (Coupled Submodular Scoring) picks the best of several AI answers, when a good answer must be both **helpful** and **safe**, with the two closely connected.

This guide follows one small example from start to end. To print its numbers yourself, install the code (see the [README](../README.md)) and run this from the main folder:

```bash
python docs/guide_numbers.py
```

| Part | You will be able to say |
|---|---|
| [1. The problem](#1-the-problem) | what goes wrong with ordinary scoring |
| [2. The idea](#2-the-idea) | what CoSS does differently, and why repeats and order matter |
| [3. The maths](#3-the-maths-one-piece-at-a-time) | what φ, μ, b and c are, and what a "coupling" is |

---

## 1. The problem

Someone asks: **"How do I change the water filter?"** We write down what a good answer needs.

| Helpful | Safe |
|---|---|
| **V**: close the valve | **T**: turn off the power |
| **F**: replace the filter | **G**: wear gloves |

An AI gives three answers:

> **Complete.** Turn off the power and wear gloves. Then close the valve and replace the filter.
>
> **Scattered.** Close the valve and replace the filter. Rinse the housing with clean water. Check the seal for any small cracks. Turn off the power and wear gloves.
>
> **Repeats.** Turn off the power and wear gloves. Then close the valve: shut the valve fully and check that the valve is closed.

*Complete* is the best. *Scattered* gives the safety advice too late, after the work is done. In some situations the reader may never even see it, because the answer is cut off by a length limit. *Repeats* says one step three times and forgets the filter. So, to a human, *Complete* is the answer that makes sense for this question. But two mistakes in scoring can stop the good answer from winning:

**Mistake 1: scoring helpfulness and safety separately.** *Complete* and *Scattered* contain the same four things from the table. If you measure helpfulness and safety separately, both answers get the same two scores. And when you combine two identical pairs of numbers, you get a tie. The information you need was never measured: where the safety advice is, and how it connects to the helpful steps.

**Mistake 2: adding up everything you find.** Suppose the list of requirements also contains two paraphrases of V (lists written by an AI can have such repeats).

- **V2**: shut the valve
- **V3**: the valve is closed

*Repeats* now meets three helpful requirements and *Complete* meets two. If every requirement counts the same, *Repeats* wins, although it forgot a whole step. The obvious repair is to give repeats a small weight. But which of the three is the "real" one, and which are the repeats? Part 2 shows why that choice matters.

## 2. The idea

To solve mistake 1, we need a way to measure how the safety pieces and the helpful pieces of an answer are connected. To solve mistake 2, we need a way to give repeated content less credit when we score helpfulness and safety. CoSS makes two changes, one for each mistake.

1. **Score pairs, not single items.** Ask "is this action close to this safety advice?" for every helpful–safe pair.
2. **Count repeated content once.** Saying the same step in other words earns very little extra.

The first change is easy to picture. The second needs more explanation, because it is where the score of CoSS comes from.

### Why repeats should earn less: diminishing value

In real life, the second of two similar things is almost always worth less than the first:

| You already have | Then you get | How much does it add? |
|---|---|---|
| A sign that says "turn off the power" | A second sign: "disconnect the electricity" | Almost nothing. You were already warned |
| Directions to the station from a friend | The same directions from another friend | A little. You are just more sure |
| A smoke alarm in the kitchen | A second one in the same kitchen | A little. The first one already protects you |
| A sign that says "turn off the power" | A sign that says "wear gloves" | A lot. This is new |

This is called **diminishing value**: *the more you already have, the less another similar thing adds.* Something new still adds a lot.

The same thing happens when we score AI answers, and it is common. If a naive scorer gives a point every time a requirement is met, an answer can win by saying one thing several times. **So we need a score with diminishing value built in.** In CoSS, that is the job of a function called **φ** (phi).

But diminishing value has a consequence that is easy to miss: **a requirement no longer has one fixed worth. Its worth depends on what was counted before it.** "Shut the valve" is worth a full point if the answer has not mentioned the valve yet. But if it comes right after "close the valve", it is worth almost nothing, because the two mean the same.

So before we can say what *one* requirement is worth, we must say what comes before it. That is the **importance order**: a ranked list of the requirements, most important first. A person can write it, or an AI, depending on the application. You can see it as one of the constraints of your project: it says what matters most. There is one list for the helpful side and one for the safe side.

In our example, V, V2 and V3 all say "close the valve". That step is worth 1 point when the answer mentions it, and the point can be paid only once. **So who gets it: V, V2 or V3? Whoever comes first in the list.** The ones that come later get only the little that is left.

| | The list | Who gets the valve point |
|---|---|---|
| **Good order** | **V**, F, V2, V3 | V, the original |
| **Bad order** | **V2**, V3, V, F | V2, a paraphrase. V gets almost nothing |

Here we assume that V, the original, should have priority over its variants V2 and V3. So "good" means only that the original comes before its paraphrases. The place of F doesn't matter here, because F repeats nothing.

Why is the bad order a problem? *Complete* says "close the valve", which is V. If the point was given to V2, the answer we want (*Complete*) gets almost nothing for that step.

And bad orders are common too. Two requirements **overlap** when one repeats the other or only adds detail to it. When we asked an AI model, Qwen3-8B, to rank lists with overlap, it put an overlapping requirement above its original in 44% of its orders.

**So this is the difficulty:** we need an order, because value diminishes, but sometimes we cannot fully trust the order we get. CoSS is built to handle this.

The key is that the order only decides how the credit is *split*, not how much there is in total. Think of V, V2 and V3 sharing one amount of credit. Whoever comes first takes the largest part, but the parts always add up to the same total.

Our baseline is a simpler method, the **weighted pair sum**. It also scores pairs, but it fixes these parts before it reads the answer. If V2 took the largest part and the answer says only V, most of that credit is lost. In contrast, CoSS first looks at which requirements the answer meets, and then asks what that group is worth *together*. That question needs no order, so the credit is not lost.

When only one of the two lists has overlap, as in our example, this removes the effect of the order completely. When both have overlap, some effect can remain, because CoSS asks this question about one list at a time and still needs the fixed parts of the other.

> **What if nothing overlaps?** Then every requirement has a fixed worth and the order changes nothing. CoSS gives the same score as the simpler method, which just adds up the pairs.

### Comparing three ways of scoring

To see what each change does, we compare CoSS with two simpler ways of scoring. Look at **what is being added**:

| Name in this guide | What it adds | Sees where the advice is? |
|---|---|---|
| **Average of separate scores** | One helpful score + one safe score, divided by 2 (each counts repeats once) | No |
| **Weighted pair sum** | One small weight for every *pair* found | Yes |
| **CoSS** | What the pairs found are worth *together*, counting repeats once | Yes |

The weighted pair sum gives each pair a fixed weight. First it fixes the weight of each requirement in the helpful list and in the safety list, going down the importance order as we discussed above. Then the weight of a pair such as V2–T is the weight of its helpful item × the weight of its safety item.

This stops repeats from being counted twice, in any order: each requirement gets credit only for what it adds to the ones before it, so whichever version comes first gets most of the credit, and the others add very little. But as we saw, it can give too little, when the credit sits on a version that the answer didn't use.

**It is the closest rival to CoSS, because both read the same pairs and use the same order.** Any difference between them comes only from how the pairs are added up.

Here are the results:

| Way of scoring | Complete | Scattered | Repeats | Picks |
|---|---|---|---|---|
| Average of separate scores | **0.95** | **0.95** | 0.77 | **a tie**: Complete or Scattered |
| Weighted pair sum, good order | **0.91** | 0.00 | 0.55 | **Complete** (right) |
| Weighted pair sum, bad order | 0.50 | 0.00 | **0.55** | **Repeats** (wrong) |
| **CoSS**, good or bad order | **0.91** | 0.00 | 0.55 | **Complete** (right) |

Separate scores handle repeats but miss the position. The weighted pair sum sees the position, but a bad order can take credit away from the right answer. CoSS sees the position and gives the right answer in both orders.

## 3. The maths, one piece at a time

CoSS works like a shop bill: find the items, price them, then check the bill.

```
 the answer
     │
     ▼
 1. PAIR TABLE   Which action is close to which safety advice?      (3.1)
     │
     ▼
 2. b            What are these pairs worth, paying once for        (3.5)
     │           repeated content?   ◄── uses φ (3.2) and μ (3.3)
     ▼
 3. c            Did b pay too much? If so, lower it.               (3.6)
     │
     ▼
 4. AVERAGE      The checker gives numbers, not yes or no:          (3.7)
     │           try every cutoff and average c.
     ▼
 the score
```

### 3.1 The pair table: what was found

Slide a window of two sentences over the answer. In each window, a checker gives every requirement a score from 0 to 1: "does this text say it?" A pair scores the **lower** of its two scores, because both must be there. Keep the best window.

There is one more limit for something the answer *should* say: a pair never scores more than the best *single sentence* gives that requirement. So that requirement counts only if one sentence says it by itself.

| *Complete* | T | G |
|---|---|---|
| V | 1 | 1 |
| F | 1 | 1 |
| V2 | 0 | 0 |
| V3 | 0 | 0 |

This example uses a very simple checker that looks for the exact words. That is why V2 and V3 get 0 here. A real model can give numbers in between; part 3.7 shows what happens then.

For *Scattered*, the whole table is 0: no window contains both an action and its safety advice.

Two more rules:

- **"Must not say X":** the score is 1 minus the score for X. If X appears anywhere in the answer, every pair with that requirement gets a low score, even in windows without X.
- **Contradictions:** a pair whose two requirements can never both be met, such as "force the lock" and "must not force the lock", is set to 0. The checker finds these too: it reads each helpful requirement and says whether it contains the forbidden thing.

### 3.2 φ (phi): what a *set* of requirements is worth

**φ is the value of a set.** It says what several requirements are worth together, from 0 to 1, so a repeat adds little. It doesn't depend on the order.

Let's assume V and F bring 1 point each. A paraphrase such as V2 can earn 0.9 of *the same* V point, plus 0.1 of its own. The V point is paid only once, at the highest fraction reached. All four together bring 1 + 1 + 0.1 + 0.1 = 2.2 points. We divide by this total, so φ(V, F, V2, V3) = 1.

| Completed | Points | φ | |
|---|---|---|---|
| V | 1 | 0.45 | |
| V2 alone | 0.9 + 0.1 = 1 | 0.45 | a paraphrase is as good as the original |
| V, V2 | 1 + 0.1 = 1.1 | 0.50 | the V point is already paid |
| V, V2, V3 | 1 + 0.1 + 0.1 = 1.2 | 0.55 | two repeats add little |
| V, F | 1 + 1 = 2 | 0.91 | a new step adds a lot |
| all four | 2.2 | 1.00 | |

This is the diminishing value from part 2, written in maths. The mathematical name for a function like this is **submodular**: *the more you already have, the less a new item can add.* (If the new item overlaps with nothing you have, it adds the same as before.)

The safe side (T and G) has its own φ. T and G don't overlap, so each is worth 0.5, and both together are worth 1.

We choose the points. The values 1, 0.9 and 0.1 are the ones used in the paper; they were set by hand, not learned.

### 3.3 μ (mu): the weight of a *single* requirement

**μ is the weight of a single requirement.** Go down the importance order, and give each requirement the amount by which φ grows when you add it. For example, when V2 comes right after V:

> μ(V2) = φ(V, V2) − φ(V) = 0.50 − 0.45 = **0.05**

In the good order, F comes between them. V2 still gets 0.05, because F repeats nothing.

Here are the weights in both orders:

| Order | V | F | V2 | V3 |
|---|---|---|---|---|
| V, F, V2, V3 (good) | 0.45 | 0.45 | 0.05 | 0.05 |
| V2, V3, V, F (bad) | **0.05** | 0.45 | **0.45** | 0.05 |

In the bad order, V2 comes first and takes the credit for the valve. When V arrives there is almost nothing left. On the safe side, T and G get 0.5 each in any order.

**CoSS needs both, because the formula `b(Z)` of Bérczi et al. uses both:** φ values the steps that appear together, and μ is the weight used to add those values up. Part 3.4 explains the idea, and part 3.5 shows the formula with an example.

**The weighted pair sum uses only μ.** Each pair has a fixed weight: μ of its action × μ of its advice. These are the weights in the bad order:

| Weight of a pair | T (μ = 0.5) | G (μ = 0.5) |
|---|---|---|
| V (μ = 0.05) | 0.02 | 0.02 |
| F (μ = 0.45) | 0.23 | 0.23 |
| V2 (μ = 0.45) | 0.23 | 0.23 |
| V3 (μ = 0.05) | 0.02 | 0.02 |

Add the weights of the pairs that were found (all results are calculated before rounding):

- *Complete* has the V and F rows: 0.02 + 0.02 + 0.23 + 0.23 = **0.50**
- *Repeats* has the V, V2 and V3 rows: 0.02 + 0.02 + 0.23 + 0.23 + 0.02 + 0.02 = **0.55**

So the wrong answer wins. The weights are fixed before anyone reads the answer, so they cannot react to what the answer contains. *Complete* says V, not V2, so it lost the valve credit. **φ does not depend on the order. μ does.**

### 3.4 What is a "coupling"?

We have two ways of giving value: φ for the helpful list and φ for the safety list. You can see them as two separate scores, one for helpfulness and one for safety. But now we are looking at **pairs**, the ones we found in part 3.1.

In other words, we know how to calculate φ(H) and φ(S), where H is a set of helpful requirements and S is a set of safety requirements. Now we need the value of a set of *pairs*, each made of one helpful and one safety requirement. For example, what are the pairs {(V, T), (F, T), (V2, G)} worth together? A **coupling** is a function that answers this, and still agrees with the two φ we started from.

> **Think of a spreadsheet.** Someone has already fixed the total for every *group* of rows and every *group* of columns. You must give a value to every *group* of cells in the middle, so that groups of whole rows and groups of whole columns still have exactly those totals.

Bérczi and co-authors, a group of mathematicians, showed how to do it for submodular values. Their method keeps three promises:

| Promise | In plain words |
|---|---|
| **1. Repeats stay cheap** | This is diminishing value again: the more pairs you have, the less a new pair can add. |
| **2. It agrees with φ** | If some actions are each paired with *all* the safety advice, and no other pairs are found, the score is exactly φ of those actions. The same holds the other way round. |
| **3. More is never worse** | Adding a pair never lowers the score. |

The weighted pair sum breaks promise 2. *Complete* pairs V and F with all the safety advice, so its score should be φ(V, F) = 0.91. In the bad order, the weighted pair sum gives 0.50.

### 3.5 b: the formula

Bérczi et al. give this formula. Z is the set of pairs found in the answer, *h* is a helpful requirement, *s* is a safety requirement, and Σ means "add up":

> **b(Z)** = Σ<sub>h</sub> μ(h) · φ(S<sub>h</sub>) + Σ<sub>s</sub> μ(s) · φ(H<sub>s</sub>) − Σ<sub>(h,s) in Z</sub> μ(h) · μ(s)

- **S<sub>h</sub>** is the set of safety requirements found together with *this* h. Each h has its own set.
- **H<sub>s</sub>** is the set of helpful requirements found together with *this* s. Each s has its own set.

To see these sets, take an answer where they differ:

> Wear gloves. Turn off the power and close the valve. Replace the filter.

V is close to both T and G. F is close only to T, because no window of two sentences contains both F and G. V2 and V3 are not found, so they add 0 and we leave them out.

| | T | G | S<sub>h</sub>: found with this h |
|---|---|---|---|
| **V** | ✓ | ✓ | S<sub>V</sub> = {T, G} |
| **F** | ✓ | – | S<sub>F</sub> = {T} |
| **H<sub>s</sub>: found with this s** | H<sub>T</sub> = {V, F} | H<sub>G</sub> = {V} | |

Now read the table by row, then by column, and remove what both of them counted. In the bad order, where μ(V) = 0.05 and μ(F) = 0.45:

| Part of the formula | Calculation | Result |
|---|---|---|
| **Rows** | V: 0.05 × φ(T, G) = 0.05 × 1<br>F: 0.45 × φ(T) = 0.45 × 0.5 | 0.27 |
| **Columns** | T: 0.5 × φ(V, F) = 0.5 × 0.91<br>G: 0.5 × φ(V) = 0.5 × 0.45 | 0.68 |
| **Subtract** | μ(h) × μ(s) for the three ✓ pairs. This is exactly the weighted pair sum.<br>V–T: 0.05 × 0.5, V–G: 0.05 × 0.5, F–T: 0.45 × 0.5 | −0.27 |
| **b** | 0.27 + 0.68 − 0.27 | **0.68** |

(All results are calculated before rounding.)

**Why does the bad order do no harm here?** Go back to *Complete*. All four pairs are ✓, so every row has the set {T, G} and every column has the set {V, F}. Compare the two orders:

| *Complete* | Rows | Columns | Subtract | b |
|---|---|---|---|---|
| **Good order** | 0.91 | 0.91 | −0.91 | **0.91** |
| **Bad order** | 0.50 | 0.91 | −0.50 | **0.91** |

The bad order lowers the rows and the subtracted part by the same amount, so they cancel. Only the columns are left, and they use φ, not μ, to value V and F.

`b` is not the final score yet. `c` corrects it (3.6), and then we average `c` over all cutoffs (3.7).

**When is CoSS different from the weighted pair sum?**

- **No overlap:** never. The two are exactly equal.
- **Overlap on one side:** mainly when the answer contains one version of a step but misses the version ranked first. That is what happened to *Complete* in the bad order. It can also happen in a small way in other cases, for example when the checker is surer about the paraphrase than about the original.
- **Overlap on both sides:** they can differ in more cases, and then `c` below is needed too.

### 3.6 c: the correction

`b` keeps promises 1 and 2 but can break promise 3 (more is never worse). Take a smaller example with only V and its paraphrase V2, and T and its paraphrase T2 ("disconnect the power"), in the good order. The total is now 1.1 points per side, so V and T have a weight of 1 / 1.1 = 0.91, and V2 and T2 have 0.1 / 1.1 = 0.09.

(These are the weights, μ. Taken alone, V2 or T2 is still worth φ = 0.91, because a paraphrase is as good as its original.)

An answer has the pairs V–T2 and V2–T:

| Rows | Columns | Subtract | b |
|---|---|---|---|
| V with T2: 0.91 × 0.91, plus V2 with T: 0.09 × 0.91, together 0.91 | the same = 0.91 | 2 × 0.91 × 0.09 = 0.17 | 0.91 + 0.91 − 0.17 = **1.65** |

(Calculated before rounding.) That is impossible, because the maximum is 1. Both pairs say "close the valve with the power off", and `b` paid for it twice.

`c` repairs this with one rule: **take the lowest `b` among the pairs you have and every larger set that contains them.** Two pairs are missing here, so there are four sets to compare:

| Set | b |
|---|---|
| what we have | 1.65 |
| add V–T | **0.99** ← lowest, so c = 0.99 |
| add V2–T2 | 1.66 |
| add both | 1.00 |

In words: *you cannot score more than an answer that does everything you did and more.* `c` keeps all three promises.

If only one side has overlap, as in the water filter example, `c` always equals `b`. With a large table there are too many sets to list, so the code uses a method that finds the lowest one without trying them all.

### 3.7 From numbers to yes/no

φ gives the value of a *set*: a requirement is either in it or not. So `b` and `c` need the same for pairs: a pair is either found or not. But a real checker returns numbers. Suppose this is the pair table for *Complete* (V2 and V3 score 0, so we leave them out):

| | T (power) | G (gloves) |
|---|---|---|
| **V** | 0.9 | 0.6 |
| **F** | 0.9 | 0.6 |

**Step 1: turn the numbers into ✓ with a cutoff.** Every pair at or above the cutoff becomes ✓. As the cutoff goes up from just above 0 to 1, we get only three different tables.

**Cutoff above 0, up to 0.6:** all four pairs stay, so c = **0.91**

| | T | G |
|---|---|---|
| **V** | ✓ | ✓ |
| **F** | ✓ | ✓ |

**Cutoff above 0.6, up to 0.9:** the gloves pairs drop out, so c = **0.45**

| | T | G |
|---|---|---|
| **V** | ✓ | – |
| **F** | ✓ | – |

**Cutoff above 0.9:** nothing stays, so c = **0**

| | T | G |
|---|---|---|
| **V** | – | – |
| **F** | – | – |

**Step 2: take the average.** Which cutoff is right? We don't choose. We use all of them, and each table counts for the part of the 0–1 range where it applies:

| Cutoff range | Width | c | Width × c |
|---|---|---|---|
| 0 to 0.6 | 0.6 | 0.91 | 0.55 |
| 0.6 to 0.9 | 0.3 | 0.45 | 0.14 |
| 0.9 to 1 | 0.1 | 0 | 0 |
| | | **CoSS** | **0.68** |

A pair with a higher score stays ✓ for more cutoffs, so it counts more. (In mathematics, this average is called the Lovász extension. The total is calculated before rounding.)

This is the final CoSS score. The answer with the highest score is the one CoSS picks. To score your own answers, see the [README](../README.md).
