## 1. Items where plain != stored baseline
- 3hop2__92991_89854_76291: baseline '2014' -> plain '2015' (plain right: True; plain margin -3.13); arms counted fixed 14/25
- 2hop__20536_96912: baseline 'The London Mathematical Society' -> plain "The British Parliament or the Royal Society of London (implied from context, as Adam Smith's argument was influential in British policy, and the British Empire's shift is discussed; however, no specific award named directly after Adam Smith is explicitly tied to a giver in the documents. But the Adam Smith Prize is awarded by the" (plain right: False; plain margin -10.89); arms counted fixed 0/25
- 4hop1__105688_17130_70784_79935: baseline 'The region that lies to the north of Israel (where Eyal Golan is located) and the Persian Gulf is generally considered to be the Arabian Peninsula. According to Document 4, before the modern era, the Arabian Peninsula was divided into four distinct regions: Hejaz, Najd, Southern Arabia, and Eastern' -> plain 'The question asks for the creation date of the region to the north of where Eyal Golan is located (Israel) and the Persian Gulf. From the documents, Israel is in Western Asia, bordered by Lebanon, Syria, Jordan, and the Palestinian territories, with the Persian Gulf to the southeast via the Gulf of A' (plain right: False; plain margin +5.71); arms counted fixed 0/25
- 2hop__133241_33564: baseline "Late 19th century (founded in 1945 as Vestas, but Agni-V's organization, DRDO, was founded in the late 1950s as part of India's Integrated Guided Missile Development Program)." -> plain "Late 19th century (founded in 1945 as part of India's defense research establishment, within the broader context of post-independence India's industrialization era)" (plain right: False; plain margin -1.54); arms counted fixed 0/25
- 3hop1__109113_720914_41132: baseline '6' -> plain '3' (plain right: False; plain margin -4.00); arms counted fixed 0/25

## 2. Reproduction arm vs targeted run (B200)
mismatches 19; of them plain != baseline: 1
fixed: targeted 21, repro 20, both 20, only targeted 1, only repro 0
- 2hop__37656_36240: B200 'in that ark of Noah, which is that ark o' (+23.79) | A6000 'in that ark of Noah, which is that ark o' (+23.65)
- 2hop__827995_159109: B200 'Sal, Cape Verde' (-20.70) | A6000 'Sal International Airport, Sal, Cape Ver' (-21.14)
- 2hop__91021_19033: B200 'The pre-show.' (+8.04) | A6000 'In the pre-show.' (+7.76)
- 2hop__96410_159054: B200 'The Bourne Betrayal by Eric Van Lustbade' (-3.62, right) | A6000 'The Bourne Betrayal is based on a story ' (-4.25, right)
- 3hop1__374018_160713_77246: B200 'Hindu' (-26.15) | A6000 'Sindhu (river)' (-26.00)
- 2hop__123166_47134: B200 'The Tiger and The Tiger Cub Cocky Nation' (-6.63) | A6000 'The Tiger' (-8.21)
- 2hop__20268_42004: B200 'Holyrood area of Edinburgh of Edinburgh' (-10.12) | A6000 'Holyrood area of Edinburgh' (-9.79)
- 2hop__632870_22402: B200 'emergitus professor' (-15.51) | A6000 'emeritus professor' (-15.45)
- 3hop1__398232_326948_78782: B200 'Battle of the Monongahela' (-3.39) | A6000 'Battle of the Monongahela of the Mononga' (-3.53)
- 3hop1__595371_40769_64047: B200 'The question contains a confusion: the S' (-2.00) | A6000 'The question contains a confusion: the S' (-2.00)
- 3hop2__9988_73205_70784: B200 'Armenia, Azerbaijan, Bahrain, Cyprus, Eg' (+18.96, right) | A6000 'Cyprus, Israel, Turkey, and the Black Se' (+19.45)
- 3hop1__559908_42197_18397: B200 'Napoleon announced that he would interve' (-18.15) | A6000 'Napoleon announced that he would interve' (-18.23)
- 4hop1__105688_17130_70784_79935: B200 'The question is unclear and self-referen' (+112.07) | A6000 'The question is unclear and contains rep' (+114.01)
- 2hop__32441_522949: B200 'The question is based on a misunderstand' (+2.33) | A6000 'The question is based on a misunderstand' (+2.60)
- 2hop__45126_807969: B200 'The Golden Boot is awarded to the top Pr' (-15.57) | A6000 'The Golden Boot is awarded to the top Pr' (-15.67)
- 2hop__525581_161450: B200 'Aliabad County, Aqqala County, Azadshahr' (-50.78) | A6000 'Aliabad County, Aqqala County, Azadshahr' (-51.77)
- 2hop__864101_135373: B200 'The Sea of Sardinia is a body of water i' (-8.95) | A6000 'The Sea of Sardinia is a body of water i' (-8.42)
- 3hop1__159803_89752_75165: B200 'The question is ambiguous and does not c' (-12.55) | A6000 'The question is asking for the populatio' (-12.41)
- 4hop1__726391_153080_159767_81096: B200 'Mingus did not win the Indy car race; th' (-16.11) | A6000 'Mingus did not win the Indy car race; th' (-17.22)

## 3. Fixed per arm: as reported / excluding the 5 / against plain (arm right, plain wrong)
| arm | reported | excl. 5 (of 123) | vs plain |
|---|---|---|---|
| outlier | all heads | additive | 17 | 17 | 17 |
| outlier | all heads | additive strong | 17 | 17 | 17 |
| outlier | all heads | power | 17 | 17 | 17 |
| outlier | all heads | log | 17 | 17 | 17 |
| outlier | 256 heads | additive | 20 | 19 | 19 |
| outlier | 256 heads | additive strong | 19 | 18 | 18 |
| outlier | 256 heads | power | 20 | 20 | 20 |
| outlier | 256 heads | log | 20 | 19 | 19 |
| outlier | 64 heads | additive | 22 | 21 | 21 |
| outlier | 64 heads | additive strong | 20 | 19 | 19 |
| outlier | 64 heads | power | 23 | 23 | 23 |
| outlier | 64 heads | log | 22 | 21 | 21 |
| soft p8 | all heads | additive | 12 | 11 | 11 |
| soft p8 | all heads | additive strong | 15 | 15 | 15 |
| soft p8 | all heads | power | 17 | 17 | 17 |
| soft p8 | all heads | log | 12 | 11 | 11 |
| soft p8 | 256 heads | additive | 11 | 10 | 10 |
| soft p8 | 256 heads | additive strong | 13 | 12 | 12 |
| soft p8 | 256 heads | power | 16 | 16 | 16 |
| soft p8 | 256 heads | log | 11 | 10 | 10 |
| soft p8 | 64 heads | additive | 10 | 9 | 9 |
| soft p8 | 64 heads | additive strong | 13 | 12 | 12 |
| soft p8 | 64 heads | power | 18 | 18 | 18 |
| soft p8 | 64 heads | log | 11 | 10 | 10 |
| soft p8 original (repro) | 20 | 20 | 20 |

## 4. Overlap of fixes
outlier: union over 12 arms 33, fixed in every arm 6
  all-heads arms identical sets: False; union 28
soft p8: union over 12 arms 29, fixed in every arm 5
  all-heads arms identical sets: False; union 23
union of all 24 arms 40; best arm outlier | 64 heads | power 23; outlier 64 power vs soft p8 repro: both 14
