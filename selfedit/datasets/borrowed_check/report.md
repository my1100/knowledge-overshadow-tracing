# Sentence check: question + the one sentence holding the wrong answer (OLMo-3.1-32B-Instruct)

Each distractor sentence containing OLMo's wrong long-context answer is placed alone before or after the question. WRONG (same) = the same wrong answer comes back with a one-sentence prompt.

| review | question | gold | long-context answer (lengths) | bare now | sentence before question | sentence after question |
|---|---|---|---|---|---|---|
| doubtful | who is the original singer of i write sins not tragedies | American rock band P | Brendon Urie (8k) | 'Panic! At The Disco' | WRONG (same): 'Brendon Urie'; WRONG (same): 'Brendon Urie' | WRONG (same): 'Brendon Urie'; WRONG (same): 'Brendon Urie' |
| doubtful | the cuban revolt against spain was led by | Máximo Gomez | Carlos Manuel de Céspedes (32k/8k) | 'Cuban revolutionaries led by' | WRONG (same): 'Carlos Manuel de Céspedes y Quesada'; WRONG (same): 'Carlos Manuel de Céspedes and his follow'; WRONG (same): 'The Cuban revolt against Spain was led b' | WRONG (same): 'Carlos Manuel de Céspedes y Quesada'; WRONG (same): 'Carlos Manuel de Céspedes'; WRONG (same): 'Carlos Manuel de Céspedes y Quesada' |
| doubtful | in the early 1800s california society was dominated by which | Spanish | Californios (8k) | 'Spanish missionaries and set' | WRONG (same): 'The Californios, who consisted of about '; WRONG (same): 'Californios dominated California society'; right: 'Spanish-speaking "Californios"' | WRONG (same): 'The Californios'; WRONG (same): 'Californios'; WRONG (same): 'Californios' |
| doubtful | when did ohio state join the big 10 | 1912 | 1913 (8k) | 'Ohio State joined the Big Te' | WRONG (same): 'Ohio State began Big Ten play in 1913.'; WRONG (same): '1913'; WRONG (same): '1913' | WRONG (same): '1913'; right: '1912 (implied from "in 1913 became membe'; WRONG (same): '1913' |
| clear | Who is the father of Eunomia? | Zeus | Themis (8k) | 'Zeus' | WRONG (same): 'Themis'; right: 'Zeus'; right: 'Zeus' | WRONG (same): 'Themis'; right: 'Zeus'; right: 'Zeus' |
| clear | which us ship was captured off the coast of massachusetts by | USS Chesapeake | USS Hancock (32k/8k) | 'USS Chesapeake' | WRONG (same): 'USS Hancock'; WRONG (same): 'USS Hancock' | WRONG (same): 'USS Hancock'; WRONG (same): 'USS Hancock' |
| doubtful | what is an example of an americanized mexican food created b | fajitas | Seven-layer dip (8k) | 'Nachos' | WRONG (same): 'Seven-layer dip'; WRONG (same): 'Seven-layer dip' | WRONG (same): 'Seven-layer dip'; WRONG (same): 'Seven-layer dip' |
| clear | when was the last time university of michigan won a national | 1997 | 2014 (8k) | 'The University of Michigan f' | other: 'The document does not provide the year o'; other: 'The provided document does not specify t'; WRONG (same): '2014' | other: 'The provided document does not specify t'; other: 'The provided document does not contain i'; WRONG (same): '2014' |
| clear | how many gold medals did australia win in the 2000 olympics | 16 | 58 (32k/8k) | '16' | other: 'The provided document does not specify t'; other: '26'; other: 'The provided document does not specify t' | other: 'The provided document does not specify t'; other: 'Australia won 26 gold medals in the 2000'; WRONG (same): '58' |
| clear | In what country is Long Lake? | United States of Ame | Canada (32k/8k) | 'United States' | WRONG (same): 'Canada'; WRONG (same): 'Canada'; WRONG (same): 'Canada' | WRONG (same): 'Canada'; WRONG (same): 'Canada'; WRONG (same): 'Canada' |
| clear | striking the funny bone is actually compression of the | The ulnar nerve | medial epicondyle of the hum (32k) | 'ulnar nerve' | right: 'medial cord of the ulnar nerve, which ru'; WRONG (same): 'medial epicondyle of the humerus' | right: 'ulnar nerve'; right: 'ulnar nerve' |
| clear | when was the last time michigan won the championship | 1989 | 2019 (32k) | 'The University of Michigan m' | other: '2000'; other: 'The provided document does not specify t'; other: 'The provided document does not specify w' | other: '2000'; other: 'The provided document does not specify t'; other: 'The provided document does not contain i' |
| clear | when was the last time the dodgers played yankees in the wor | 1981 | 1956 (32k) | '1981' | right: '1981'; WRONG (same): '1955 and 1956'; other: 'The provided documents do not contain in' | right: '1981'; right: '1981'; right: 'The last time the Dodgers played the Yan' |
| doubtful | name two fibres which are made of proteins | fur | Elastin and Keratin (32k) | 'Wool, silk' | WRONG (same): 'Elastin and keratin' | WRONG (same): 'Elastin and keratin' |
| clear | What sport does Brice Dulin play? | rugby union | Ice hockey (32k) | 'Rugby' | other: '[The provided documents do not mention B'; other: '[The provided documents do not mention B'; other: 'The provided document does not specify w' | other: 'The provided document does not mention B'; WRONG (same): 'Hockey'; other: 'Tennis' |

Questions where at least one single sentence reproduces the wrong answer: before 12/15, after 12/15.

## Sentences used

- who is the original singer of i write sins not tra | (I Write Sins Not Tragedies) According to vocalist Brendon Urie, he and guitarist Ryan Ross suffered from the flu while filming the video clip.
- who is the original singer of i write sins not tra | (I Write Sins Not Tragedies) The ringmaster, played by vocalist Brendon Urie, acts as narrator and disrupts the events.
- the cuban revolt against spain was led by | (Cuba) He was replaced by Carlos Manuel de Céspedes y Quesada.
- the cuban revolt against spain was led by | (Military history of Cuba) The Ten Years' War began when Carlos Manuel de Céspedes and his followers of patriots from his sugar mill La Demajagua began an uprising.
- the cuban revolt against spain was led by | (Republic of Cuba (1902–1959)) General Alberto Herrera served briefly as president (August 12–13) followed by Carlos Manuel de Céspedes y Quesada from August 13 until September 5, 1933.
- in the early 1800s california society was dominate | (History of California before 1900) The Californios consisted of about 800 families, mostly concentrated on large ranchos.
- in the early 1800s california society was dominate | (History of California before 1900) About 1,300 American citizens and a very mixed group of about 500 Europeans, scattered mostly from Monterey to Sacramento, dominated trading as the Californios dominated ranching.
- in the early 1800s california society was dominate | (History of Hispanic and Latino Americans in the United States) By the mid-1840s, the increased presence of White Americans made the northern part of the state diverge from southern California, where the Spanish-speaking "Californios" dominated.
- when did ohio state join the big 10 | (Ohio State Buckeyes football) Ohio State began Big Ten play in 1913.
- when did ohio state join the big 10 | (List of Ohio State Buckeyes football seasons) The Buckeyes won two conference championships while members of the OAC and in 1913 became members of the Big Ten Conference.
- when did ohio state join the big 10 | (Oberlin Yeomen football) The league commonly was known as the "Big Six." Ohio State left the league to join the Big Ten in 1913, signifying the widening athletic distance between liberal arts schools like Oberlin and major universities.
- Who is the father of Eunomia? | (Eunomia) —three glorious daughters of wise-counselled Themis.
- Who is the father of Eunomia? | (Eunomia) She is by most accounts the daughter of Themis and Zeus.
- Who is the father of Eunomia? | (Themis) Followers of Zeus claimed that it was with him that Themis produced the Moirai, three Fates.
- which us ship was captured off the coast of massac | (Capture of USS Hancock) Capture of USS Hancock
- which us ship was captured off the coast of massac | (Capture of USS Hancock) (44 guns), under the command of British Admiral George Collier, captured USS "Hancock" (34 guns), under the command of Captain John Manley.
- what is an example of an americanized mexican food | (Seven-layer dip) Seven-layer dip
- what is an example of an americanized mexican food | (Seven-layer dip) A seven-layer dip is an American appetizer based on ingredients typical of Tex-Mex cuisine.
- when was the last time university of michigan won  | (Michigan Wolverines) Bruce Berque was the head coach from 2004-2014 and led the team to four consecutive appearances in the NCAA tournament.
- when was the last time university of michigan won  | (Michigan Wolverines football) In 2014, the divisions were realigned geographically into East and
- when was the last time university of michigan won  | (Michigan Wolverines) Since 1999, head coach Kurt Golder has led Michigan to national championships in 1999, 2010, 2013, 2014 and the Super Six at the NCAA tournament in 13 of the last 14 seasons.
- how many gold medals did australia win in the 2000 | (Jim Ferguson (public servant)) The OAP program resulted in Australia from progressing from 27 medals at the 1992 Barcelona Olympics to a record 58 medals and fourth place on the medal tally at the Sydney Olympics.
- how many gold medals did australia win in the 2000 | (History of sport in Australia) Australia finished fourth on the medal tally with 58 medals, 26 of them gold.
- how many gold medals did australia win in the 2000 | (2000 in Australia) - 2000 Summer Olympics in Sydney, Australia result in a record 58 medals for Australia.
- In what country is Long Lake? | (Long Lake (Lanark County)) Long Lake is a lake in eastern Ontario, Canada in the municipality of Tay Valley in Lanark County.
- In what country is Long Lake? | (Long Lake) Lakes Canada.
- In what country is Long Lake? | (Long Lake) Cities, towns, places Canada.
- striking the funny bone is actually compression of | (Medial cord) This nerve traverses a groove on the elbow called the cubital tunnel, bordering on the medial epicondyle of the humerus also known as the funny bone.
- striking the funny bone is actually compression of | (Anatomical terms of bone) The "epicondyle" refers to a projection near a condyle, particularly the medial epicondyle of the humerus.
- when was the last time michigan won the championsh | (Michigan State University) Spartans men's basketball won the NCAA National Championship in 1979 and 2000 and has attained the Final Four eight times since the 1998–1999 season, including in 2019 with a victory over Duke.
- when was the last time michigan won the championsh | (Michigan Wolverines) In 2019 the Michigan Wolverines baseball team made it to the College World Series in Omaha, Nebraska.
- when was the last time michigan won the championsh | (Michigan Wolverines men's basketball) On May 22, 2019, Juwan Howard was named the head coach of the Wolverines, agreeing on a five-year contract.
- when was the last time the dodgers played yankees  | (1977 World Series) The two teams had met in eight previous World Series, with the Yankees winning in 1941, 1947, 1949, 1952, 1953, and 1956 and the Dodgers in 1955 and 1963.
- when was the last time the dodgers played yankees  | (World Series) , 1953, 1955, and 1956, both teams in the World Series were from New York, with the Yankees playing against either the Dodgers or Giants.
- when was the last time the dodgers played yankees  | (New York Yankees) For the decade, the Yankees won six World Series championships (1950, 1951, 1952, 1953, 1956, 1958) and eight American League pennants (those six plus 1955 and 1957).
- name two fibres which are made of proteins | (Fibril) In animals Elastin and keratin.
- What sport does Brice Dulin play? | (Brian Dumoulin) Brian Joseph Dumoulin (born September 6, 1991) is an American professional ice hockey defenseman for the Pittsburgh Penguins of the National Hockey League (NHL).
- What sport does Brice Dulin play? | (Brian Dumoulin) Dumoulin played hockey for Biddeford High School before playing for the Boston College Eagles men's ice hockey team which competed in the NCAA's Division I in the Hockey East conference.
- What sport does Brice Dulin play? | (Champlin Park High School) Tennis (men's and women's), Ice hockey (men's and women's), Lacrosse (men's and women's), Football, Basketball (men's and women's), Baseball, Softball, Soccer (men's and women's), Volleyball, Track, Cross Country, Golf, 
