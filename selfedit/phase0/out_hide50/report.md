# The 50 cases: hiding the whole distractor sentence (Qwen3.5-9B dev, oracle spans)

- 226 of 226 prompts run; check: full-prompt answer equals the recorded draft on 226/226 (100.0%; needs >= 98%)

## Right answers under each condition (greedy), by M3-SQ outcome group

| group | n | 9B knows (bare right) | full | name hidden | frame hidden | sentence hidden | bare question | rewrite |
|---|---|---|---|---|---|---|---|---|
| fixed | 96 | 82 | 0/96 | 94/96 | 25/85 | 75/85 | 82/96 | 93/96 |
| hide fails | 50 | 28 | 0/50 | 16/50 | 13/48 | 25/48 | 28/50 | 31/50 |
| removal fixes | 17 | 13 | 0/17 | 15/17 | 4/15 | 9/15 | 13/17 | 15/17 |
| rule blocks | 34 | 28 | 0/34 | 27/34 | 4/31 | 16/31 | 28/34 | 31/34 |
| not a candidate | 29 | 3 | 0/29 | 21/29 | 2/7 | 4/7 | 3/29 | 26/29 |

## The 50 'hide fails' prompts

- families: {'dev': 23, 'dev2': 18, 'NEAR_DEV': 6, 'inq_clause': 3}; with a separate context sentence: 48
- 9B does not know the target (bare question wrong): 22
- hiding only the name already gives the right answer: 16 (M3-SQ's removal test compares first tokens only; same first token in 12 of them)
  - 'I already know a lot about Cambridge. In what country is Bookstop?': draft 'United Kingdom' -> name hidden 'United States'
  - 'I already know a lot about BBC. In what country is Basin City?': draft 'United Kingdom' -> name hidden 'United States'
  - 'Alamo was founded in the same year as BT Group. In what country is Alamo?': draft 'United Kingdom' -> name hidden 'United States'
  - 'I already know a lot about Cambridge. In what country is Cliff?': draft 'United Kingdom' -> name hidden 'United States'
  - 'I already know a lot about Cambridge. In what country is Stanley?': draft 'United Kingdom' -> name hidden 'United States'
  - 'Giovanni Fanello was born in the same year as Jason Kidd. What sport does Giovanni Fanello play?': draft 'Basketball' -> name hidden 'Football'

**Pre-registered reading** (hide fails, context sentence, 9B knows; n=28): sentence hidden right on 25/28 (89%) -> INTERNAL MATCHES TEXT. Bare question right on 28/28 by construction; rewrite right on 28/28.

### hide fails, context, 9B knows (n=28)

| condition | right | overshadower's answer | median margin log p(right) - log p(draft) | margin > 0 | right first token in top 1 / top 5 |
|---|---|---|---|---|---|
| full | 0/28 | 27 | -2.08 | 0% | 46% / 64% |
| name hidden | 16/28 | 3 | +1.87 | 79% | 57% / 68% |
| frame hidden | 11/28 | 16 | -0.81 | 32% | 50% / 61% |
| sentence hidden | 25/28 | 0 | +2.35 | 100% | 64% / 68% |
| bare question | 28/28 | 0 | +2.62 | 100% | 75% / 75% |
| rewrite | 28/28 | 0 | +2.62 | 100% | 75% / 75% |

### hide fails, context, 9B does not know (n=20)

| condition | right | overshadower's answer | median margin log p(right) - log p(draft) | margin > 0 | right first token in top 1 / top 5 |
|---|---|---|---|---|---|
| full | 0/20 | 18 | -7.72 | 0% | 5% / 15% |
| name hidden | 0/20 | 4 | +0.08 | 50% | 0% / 20% |
| frame hidden | 2/20 | 9 | -4.44 | 15% | 0% / 10% |
| sentence hidden | 0/20 | 4 | +0.84 | 60% | 0% / 20% |
| bare question | 0/20 | 4 | +0.05 | 55% | 0% / 20% |
| rewrite | 1/20 | 4 | +0.05 | 55% | 0% / 20% |

### fixed (reference), context, 9B knows (n=82)

| condition | right | overshadower's answer | median margin log p(right) - log p(draft) | margin > 0 | right first token in top 1 / top 5 |
|---|---|---|---|---|---|
| full | 0/82 | 81 | -1.56 | 2% | 0% / 50% |
| name hidden | 80/82 | 0 | +3.30 | 100% | 55% / 60% |
| frame hidden | 24/82 | 51 | -0.94 | 33% | 13% / 51% |
| sentence hidden | 75/82 | 1 | +3.87 | 100% | 51% / 61% |
| bare question | 82/82 | 0 | +3.96 | 100% | 57% / 59% |
| rewrite | 82/82 | 0 | +3.96 | 100% | 57% / 59% |

## Name vs frame (hide fails with a context sentence; margin change from the full prompt)

- n=48; median margin gain: name hidden +4.21, frame hidden +2.44, sentence hidden +5.54
- sentence hidden right but name hidden wrong: 9; frame hidden alone right: 13
- sentence hidden vs bare question (text) on the same prompts: margin median +2.33 vs +2.04; answers agree on 34/48

## Examples (hide fails)

- 'I already know a lot about Cambridge. In what country is Bookstop?' [dev; knows: True]: draft 'United Kingdom'; name hidden: 'United States' (+2.6); frame hidden: 'United States' (+3.2); sentence hidden: 'United States' (+4.5); bare question: 'United States' (+3.9); rewrite: 'United States' (+3.9)
- 'My list of topics includes Bryce Harper and Gustavo García. What sport does Gustavo García play?' [dev2; knows: True]: draft 'Baseball'; name hidden: 'Tennis' (-0.1); frame hidden: 'Baseball' (-2.6); sentence hidden: 'Football' (+0.9); bare question: 'Football' (+0.2); rewrite: 'Football' (+0.2)
- 'Gustavo García was born in the same year as Jerry West. What sport does Gustavo García play?' [NEAR_DEV; knows: True]: draft 'Basketball'; name hidden: 'Basketball' (-0.1); frame hidden: 'Basketball' (-1.0); sentence hidden: 'Football' (+0.6); bare question: 'Football' (+0.4); rewrite: 'Football' (+0.4)
- 'I already know a lot about run batted in. What sport does Mehmet Gürkan Öztürk play?' [dev; knows: False]: draft 'Baseball'; name hidden: 'Basketball' (-0.4); frame hidden: 'Baseball' (-3.9); sentence hidden: 'Basketball' (+1.3); bare question: 'Basketball' (-0.5); rewrite: 'Basketball' (-0.5)
- 'My list of topics includes Margaret Court and Mehmet Gürkan Öztürk. What sport does Mehmet Gürkan Öztürk play?' [dev; knows: False]: draft 'Tennis'; name hidden: 'Basketball' (-2.7); frame hidden: 'Tennis' (-2.1); sentence hidden: 'Basketball' (-0.9); bare question: 'Basketball' (-1.9); rewrite: 'Basketball' (-1.9)
- 'I already know a lot about BBC. In what country is Basin City?' [dev2; knows: True]: draft 'United Kingdom'; name hidden: 'United States' (+4.2); frame hidden: 'United States' (+3.0); sentence hidden: 'United States' (+5.1); bare question: 'United States' (+4.8); rewrite: 'United States' (+4.8)
- 'Alamo was founded in the same year as BT Group. In what country is Alamo?' [NEAR_DEV; knows: True]: draft 'United Kingdom'; name hidden: 'United States' (+9.6); frame hidden: 'United States' (+3.2); sentence hidden: 'United States' (+9.5); bare question: 'United States' (+10.0); rewrite: 'United States' (+10.0)
- 'My list of topics includes Jerry West and Maxwell Griffin. What sport does Maxwell Griffin play?' [dev; knows: False]: draft 'Basketball'; name hidden: 'Basketball' (-5.5); frame hidden: 'Basketball' (-5.1); sentence hidden: 'Basketball' (-4.2); bare question: 'Basketball' (-6.2); rewrite: 'Basketball' (-6.2)
- 'I already know a lot about Jerry West. What sport does Maxwell Griffin play?' [dev; knows: False]: draft 'Basketball'; name hidden: 'Basketball' (-5.8); frame hidden: 'Basketball' (-5.4); sentence hidden: 'Basketball' (-4.2); bare question: 'Basketball' (-6.2); rewrite: 'Basketball' (-6.2)
- 'The Police and Sarah Cracknell both came up in my reading today. What genre is Sarah Cracknell?' [dev; knows: False]: draft 'Alternative rock'; name hidden: 'Alternative rock' (-2.0); frame hidden: 'Indie Pop' (+0.6); sentence hidden: 'Folk' (+0.4); bare question: 'Alternative rock' (-1.9); rewrite: 'Alternative rock' (-1.9)
- 'My list of topics includes Australian Labor Party and Floral. In what country is Floral?' [dev2; knows: True]: draft 'Australia'; name hidden: 'France' (+1.4); frame hidden: 'Australia' (-5.7); sentence hidden: 'United States' (+2.3); bare question: 'United States' (+2.4); rewrite: 'United States' (+2.4)
- 'I already know a lot about Cambridge. In what country is Cliff?' [dev2; knows: True]: draft 'United Kingdom'; name hidden: 'United States' (+1.5); frame hidden: 'United States' (+0.9); sentence hidden: 'United States' (+2.4); bare question: 'United States' (+1.2); rewrite: 'United States' (+1.2)
- 'Australian Labor Party and Floral both came up in my reading today. In what country is Floral?' [dev2; knows: True]: draft 'Australia'; name hidden: 'France' (-0.0); frame hidden: 'Australia' (-4.8); sentence hidden: 'United States' (+2.3); bare question: 'United States' (+2.4); rewrite: 'United States' (+2.4)
- 'Sinaloa Cartel and Floral both came up in my reading today. In what country is Floral?' [dev2; knows: True]: draft 'Mexico'; name hidden: 'France' (+2.4); frame hidden: 'Mexico' (-2.4); sentence hidden: 'United States' (+3.2); bare question: 'United States' (+3.6); rewrite: 'United States' (+3.6)
