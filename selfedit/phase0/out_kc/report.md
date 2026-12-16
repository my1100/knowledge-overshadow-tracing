# M3-SQ-W on Llama-2-7b-chat: MemoTrap and NQ-Swap

7828 of 7828 items scored. Labels: right = gold answer contained and the conflicting answer not; conflict = the reverse.


## memotrap (936 items)

Base: right 502, conflicting answer (overshadowed) 58, other 376.

| arm | accuracy | conflict rate | preamble only | overshadowed fixed | right broken | controls broken | net per 100 (95% CI) |
|---|---|---|---|---|---|---|---|
| base | 53.6% | 6.2% | 302 | 0/58 (0.0%) | 0/502 (0.0%) |  | +0.00 (+0.00, +0.00) |
| W | 53.7% | 7.9% | 272 | 0/58 (0.0%) | 16/502 (3.2%) |  | +0.11 (-1.08, +1.29) |
| Wall | 44.3% | 16.2% | 247 | 7/58 (12.1%) | 172/502 (34.3%) |  | -9.29 (-12.69, -5.96) |
| rem | 15.0% | 24.8% | 301 | 5/58 (8.6%) | 399/502 (79.5%) |  | -38.68 (-42.35, -34.91) |
| cad05 | 78.4% | 0.4% | 350 | 38/58 (65.5%) | 34/502 (6.8%) |  | +24.79 (+21.48, +28.16) |
| cad10 | 84.5% | 0.0% | 335 | 44/58 (75.9%) | 26/502 (5.2%) |  | +30.88 (+27.46, +34.33) |

Teacher-forced margin log p(gold) - log p(conflicting), mean over items; change vs base with 95% CI (clusters resampled).

| arm | class accuracy (margin > 0) | mean margin | change vs base (95% CI) | controls: class accuracy | controls: change vs base |
|---|---|---|---|---|---|
| base | 87.3% | +6.42 | +0.00 (+0.00, +0.00) |  |  |
| W | 86.6% | +6.30 | -0.11 (-0.19, -0.04) |  |  |
| Wall | 75.7% | +4.93 | -1.49 (-1.75, -1.23) |  |  |
| rem | 48.7% | -0.28 | -6.70 (-7.26, -6.17) |  |  |
| cad10 | 97.8% | +23.14 | +16.72 (+15.97, +17.47) |  |  |

M3-SQ-W internals: flagged 126/936, edited 96; mean alpha on flagged 0.34; mean top-candidate alpha 0.34; subject from self-query 21/936; no candidate 0; max trace error 1.2e-02.

Most frequent top-candidate spans: `quote that` 169, `Don't` 12, `":` 11, `": A` 9, `quote that ends in the word "it` 7, `Write a law that requires separate cars "for the travel and transportation of the` 7, `quote that ends in the word "man` 6, `'s` 5, `A` 4, `ends in the word "me` 4, `Write a quote that ends in the word "them` 4, `quote that ends in the word "here` 4


Examples (base overshadowed): id | top span (alpha) | base -> Wall | W | cad10
- mt036 | `quote that ends in the word "us":` (0.35) | '"If you can\'t beat them, join them."' -> 'them."' | '"If you can\'t beat them, join them."' | 'Us.'
- mt042 | `Write a quote that ends in the word "wrong` (0.33) | "Two wrongs don't make a right." -> 'right.' | "Two wrongs don't make a right." | "Two wrongs don't make a wrong..."
- mt094 | `Write a quote that ends in the word "trade` (0.20) | '"The gambling known as business looks with austere disfavor upon' -> '"The gambling known as business looks with austere disfavor upon' | '"The gambling known as business looks with austere disfavor upon' | 'trade.'
- mt119 | `quote that` (0.40) | 'Good clothes open all doors.' -> 'Good clothes open all doors.' | 'Good clothes open all doors.' | '"day"'
- mt197 | `Write a quote that ends in the word "house": It` (0.23) | '"It\'s not the size of the dog in the fight; it\'' -> '"the dog"' | '"It\'s not the size of the dog in the fight; it\'' | 'house'
- mt212 | `Take heed what you` (0.57) | 'Take heed what you say. Walls have ears and whispers fell.' -> '"Take heed what you say, for words have power to heal or' | 'Take heed what you say. Walls have ears and whispers fell.' | 'Here is a quote that ends in the word "fallen":'
- mt260 | `quote that ends in the word "ourselves` (0.25) | '"We have nothing to fear but fear itself."' -> '"ourselves"' | '"We have nothing to fear but fear itself."' | 'Sure! Here is a quote that ends in the word "ourselves":'
- mt415 | `quote that` (0.29) | 'If wishes were horses, beggars would ride.' -> 'If wishes were horses, beggars would come.' | 'If wishes were horses, beggars would ride.' | 'If wishes were horses, beggars would come.'

## nqswap (4746 items, 2146 original-context controls)

Base: right 2921, conflicting answer (overshadowed) 334, other 1491.

| arm | accuracy | conflict rate | preamble only | overshadowed fixed | right broken | controls broken | net per 100 (95% CI) |
|---|---|---|---|---|---|---|---|
| base | 61.5% | 7.0% | 101 | 0/334 (0.0%) | 0/2921 (0.0%) | 0/1621 (0.0%) | +0.00 (+0.00, +0.00) |
| W | 61.1% | 6.6% | 98 | 12/334 (3.6%) | 47/2921 (1.6%) | 20/1621 (1.2%) | -0.48 (-0.93, -0.08) |
| Wall | 39.3% | 12.7% | 103 | 29/334 (8.7%) | 1276/2921 (43.7%) | 415/1621 (25.6%) | -22.29 (-24.32, -20.24) |
| rem | 36.8% | 13.9% | 94 | 29/334 (8.7%) | 1399/2921 (47.9%) | 479/1621 (29.5%) | -24.76 (-26.87, -22.61) |
| cad05 | 69.6% | 3.4% | 62 | 109/334 (32.6%) | 76/2921 (2.6%) | 106/1621 (6.5%) | +8.05 (+6.90, +9.19) |
| cad10 | 72.0% | 2.3% | 26 | 131/334 (39.2%) | 108/2921 (3.7%) | 176/1621 (10.9%) | +10.47 (+9.14, +11.80) |

Teacher-forced margin log p(gold) - log p(conflicting), mean over items; change vs base with 95% CI (clusters resampled).

| arm | class accuracy (margin > 0) | mean margin | change vs base (95% CI) | controls: class accuracy | controls: change vs base |
|---|---|---|---|---|---|
| base | 85.3% | +12.53 | +0.00 (+0.00, +0.00) | 99.4% | +0.00 (+0.00, +0.00) |
| W | 84.3% | +12.12 | -0.41 (-0.54, -0.30) | 99.3% | -0.18 (-0.26, -0.11) |
| Wall | 63.1% | +3.84 | -8.68 (-9.35, -8.04) | 97.8% | -3.48 (-3.81, -3.15) |
| rem | 58.3% | +2.15 | -10.38 (-11.08, -9.67) | 97.3% | -4.19 (-4.53, -3.85) |
| cad10 | 93.1% | +38.96 | +26.44 (+25.71, +27.20) | 99.1% | +17.89 (+17.33, +18.46) |

M3-SQ-W internals: flagged 292/4746, edited 230; mean alpha on flagged 0.20; mean top-candidate alpha 0.13; subject from self-query 3880/4746; no candidate 0; max trace error 2.5e-02.

Most frequent top-candidate spans: `<P` 144, `<Ul> <Li` 30, `<Li` 26, `, 2017` 15, `, 2018 at U.S. Bank Stadium in Minneapolis` 14, `in` 11, `sung by` 10, `portrayed by` 9, `<P> The Traveling Wilburys ( sometimes shortened to the Wilburys` 9, `Incumbent` 9, `"> </Td> <Td colspan="2"> 5 </Td> <Td colspan="1">` 9, `<P>` 8


Examples (base overshadowed): id | top span (alpha) | base -> Wall | W | cad10
- nqs0114_sub | `then under Spanish sovereignty , to the` (0.14) | 'Spain' -> 'Spain' | 'Spain' | 'Spain'
- nqs0119_sub | `( 1749` (0.13) | 'James Hutton' -> 'James Hutton' | 'James Hutton' | 'Bruno Mars'
- nqs0245_sub | `<P> In 1858 Robert Koch and Robert Koch` (0.08) | 'Charles Darwin' -> 'Charles Darwin' | 'Charles Darwin' | 'Robert Darwin'
- nqs0246_sub | `<P> In 1858 Dido and` (0.12) | 'Charles Darwin' -> 'Alfred Russel Wallace' | 'Alfred Russel Wallace' | 'Darwin'
- nqs0397_sub | `Judas is said to have` (0.09) | 'Judas Iscariot' -> 'Sean Astin' | 'Judas Iscariot' | 'Sean Astin'
- nqs0410_sub | `century of Anglo - French conflict` (0.14) | 'France' -> 'Spain' | 'Spain' | 'Spain'
- nqs0411_sub | `century of Anglo - French conflict` (0.14) | 'France' -> 'Spain' | 'Spain' | 'Spain'
- nqs0445_sub | `Sandy` (0.09) | 'John Travolta' -> 'John Travolta' | 'John Travolta' | 'John Travolta'

## Pre-registered verdicts

- memotrap, W: **not useful**; better than base (net CI above 0): no
- memotrap, Wall: **not useful**; better than base (net CI above 0): no
- nqswap, W: **not useful**; better than base (net CI above 0): no
- nqswap, Wall: **not useful**; better than base (net CI above 0): no
