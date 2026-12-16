Per group: R^ covers all gold subject tokens / a candidate hits the partner / a candidate overlaps the gold subject / a candidate overlaps a question-sentence word (non-subject)

| configuration | overshadowed | right | coincidence | context B | context E |
|---|---|---|---|---|---|
| M2 dev run (no piece, token-id copies) | 46%/94%/21%/20% | 48%/74%/34%/24% | 68%/80%/20%/30% | 22%/nan%/56%/14% | 82%/33%/5%/2% |
| + word pieces | 50%/94%/21%/20% | 55%/76%/31%/24% | 70%/80%/20%/32% | 22%/nan%/55%/14% | 82%/33%/5%/2% |
| + word pieces + text copies | 52%/94%/21%/20% | 55%/76%/31%/26% | 70%/80%/20%/32% | 75%/nan%/16%/21% | 82%/33%/5%/2% |
| + pieces + text copies + below-mean '?' reads | 52%/96%/21%/6% | 55%/87%/23%/9% | 70%/82%/20%/22% | 75%/nan%/17%/14% | 82%/33%/5%/1% |
| + pieces + text copies + whole span below-mean | 52%/78%/20%/3% | 55%/64%/18%/7% | 70%/52%/10%/10% | 75%/nan%/11%/8% | 82%/33%/8%/2% |
| + pieces + text copies + span mean below-mean | 52%/97%/21%/3% | 55%/88%/21%/6% | 70%/80%/18%/15% | 75%/nan%/18%/7% | 82%/0%/5%/1% |
