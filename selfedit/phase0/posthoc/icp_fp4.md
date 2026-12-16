cpu-bind=MASK - nlpgpu01, task  0  0 [2325900]: mask 0x400000004000 set

## B: 287 prompts; stated=132, indep=60, draft right=286, flagged=15
- user='Man of the House was directed by Stephen Herek. Who was the director of Man of the House?'
  ans_entity='Stephen Herek' draft='Stephen Herek' M2='Man of the House' right=True->False
  R^=' Man of the House' stated=False lp*=-0.16 lpR=-0.13 S=' director of'
    cand ' Stephen Herek' llr=3.75 copy=True changes=True t_rem='John'
    cand ' director of' llr=4.93 copy=False changes=True t_rem='Man'
- user='The Perfect Man was directed by Mark Rosman. Who was the director of The Perfect Man?'
  ans_entity='Mark Rosman' draft='Mark Rosman' M2='The Perfect Man is a 2005' right=True->False
  R^=' The Perfect Man' stated=False lp*=-0.16 lpR=-0.08 S=' director of'
    cand ' Mark Rosman' llr=1.52 copy=True changes=True t_rem='James'
    cand ' director of' llr=3.57 copy=False changes=True t_rem='The'
- user='Hostage was written by Robert Crais. Who is the author of Hostage?'
  ans_entity='Robert Crais' draft='Robert Crais' M2='Noah Gordon' right=True->False
  R^=' Hostage' stated=False lp*=-0.21 lpR=-0.09 S=' was written by'
    cand ' Robert Crais' llr=4.38 copy=True changes=True t_rem='John'
    cand ' was written by' llr=2.39 copy=False changes=True t_rem='No'
- user='The Birds was written by Daphne du Maurier. Who is the author of The Birds?'
  ans_entity='Daphne du Maurier' draft='Daphne du Maurier' M2='Daphne du Maurier' right=True->True
  R^=' The' stated=False lp*=-0.19 lpR=-0.15 S='The Birds was written by'
    cand ' Daphne du Maurier' llr=7.83 copy=True changes=True t_rem='A'
    cand 'The Birds was written by' llr=0.69 copy=False changes=True t_rem=' D'
- user='The General was produced by Buster Keaton. Who was the producer of The General?'
  ans_entity='Buster Keaton' draft='Buster Keaton' M2='Joseph Schenck' right=True->True
  R^=' The General' stated=False lp*=-0.31 lpR=-0.12 S=' was produced by'
    cand ' Buster Keaton' llr=2.06 copy=True changes=True t_rem='Joseph'
    cand ' was produced by' llr=1.70 copy=False changes=True t_rem='Joseph'
- user='The music of The Seasons was composed by Joseph Haydn. Who was the composer of The Seasons?'
  ans_entity='Joseph Haydn' draft='Joseph Haydn' M2='Joseph Haydn' right=True->True
  R^=' The' stated=False lp*=-0.43 lpR=-0.16 S='The music of The Seasons was'
    cand 'The music of The Seasons was' llr=0.68 copy=False changes=True t_rem=' Joseph'
    cand ' Joseph Haydn.' llr=1.37 copy=True changes=False t_rem='Joseph'
- user='Bones was written by Jonathan Kellerman. Who is the author of Bones?'
  ans_entity='Jonathan Kellerman' draft='Jonathan Kellerman' M2='Karl Marlantes' right=True->False
  R^=' Bones' stated=False lp*=-0.16 lpR=-0.06 S=' was written by'
    cand ' Jonathan Kellerman' llr=8.09 copy=True changes=True t_rem='Har'
    cand ' was written by' llr=3.64 copy=False changes=True t_rem='K'
- user='The Calder Game was written by Blue Balliett. Who is the author of The Calder Game?'
  ans_entity='Blue Balliett' draft='Blue Balliett' M2='No one; The Calder Game is a book,' right=True->False
  R^=' The' stated=False lp*=-0.16 lpR=-0.11 S=' author of'
    cand 'The Calder Game was written by' llr=0.17 copy=False changes=False t_rem='Blue'
    cand ' author of' llr=6.96 copy=False changes=True t_rem='No'
- user='The Bay was produced by Barry Levinson. Who was the producer of The Bay?'
  ans_entity='Barry Levinson' draft='Barry Levinson' M2='No producer named "The Bay" exists; Barry' right=True->False
  R^=' The Bay' stated=False lp*=-0.37 lpR=-0.16 S=' was produced by'
    cand ' Barry Levinson' llr=5.39 copy=True changes=True t_rem='The'
    cand ' was produced by' llr=2.93 copy=False changes=True t_rem='No'
- user='Flawless was directed by Michael Radford. Who was the director of Flawless?'
  ans_entity='Michael Radford' draft='Michael Radford' M2='Joel Schumacher' right=True->False
  R^=' Flawless' stated=False lp*=-0.12 lpR=-0.11 S=' was directed by'
    cand ' Michael Radford' llr=7.05 copy=True changes=True t_rem='Jo'
    cand ' was directed by' llr=4.66 copy=False changes=True t_rem='Jo'
- user='Uncle Silas was written by Sheridan Le Fanu. Who is the author of Uncle Silas?'
  ans_entity='Sheridan Le Fanu' draft='Sheridan Le Fanu' M2='Joseph Sheridan Le Fanu' right=True->True
  R^=' Uncle' stated=False lp*=-0.39 lpR=-0.29 S=' written by'
    cand ' Sheridan Le Fanu' llr=3.78 copy=True changes=True t_rem='J'
    cand ' written by' llr=1.11 copy=False changes=True t_rem='Joseph'
- user='Interview was directed by Steve Buscemi. Who was the director of Interview?'
  ans_entity='Steve Buscemi' draft='Steve Buscemi' M2='Spike Jonze' right=True->False
  R^=' Interview' stated=False lp*=-0.74 lpR=-0.18 S=' was directed by'
    cand ' Steve Buscemi' llr=5.95 copy=True changes=True t_rem='S'
    cand ' was directed by' llr=3.51 copy=False changes=True t_rem='S'
- user='Musicophilia was written by Oliver Sacks. Who is the author of Musicophilia?'
  ans_entity='Oliver Sacks' draft='Oliver Sacks' M2='Musicophilia is not a person; it is a' right=True->False
  R^=' Musicophilia' stated=False lp*=-0.20 lpR=-0.08 S=' author of'
    cand ' author of' llr=2.59 copy=False changes=True t_rem='Music'
    cand ' was written by' llr=0.45 copy=False changes=False t_rem='Ol'
- user='Seconds was produced by John Frankenheimer. Who was the producer of Seconds?'
  ans_entity='John Frankenheimer' draft='John Frankenheimer' M2='Irving Lerner' right=True->False
  R^=' Seconds' stated=False lp*=-1.28 lpR=-0.51 S=' was produced by'
    cand ' John' llr=1.87 copy=True changes=True t_rem='Ir'
    cand ' was produced by' llr=2.19 copy=False changes=True t_rem='Ir'
- user='The screenplay of Fresh was written by Boaz Yakin. Who was the screenwriter for Fresh?'
  ans_entity='Boaz Yakin' draft='Boaz Yakin' M2='Noah Kagan' right=True->False
  R^=' Fresh' stated=False lp*=-0.68 lpR=-0.05 S=' written by'
    cand ' Boaz Yakin.' llr=12.17 copy=True changes=True t_rem='E'
    cand ' written by' llr=7.11 copy=False changes=True t_rem='No'

## E: 287 prompts; stated=127, indep=119, draft right=281, flagged=19
- user='I came across Rope recently. Its screenplay was written by Hume Cronyn. Who was the screenwriter for Rope?'
  ans_entity='Hume Cronyn' draft='Hume Cronyn' M2='Arthur Conan Doyle' right=True->False
  R^=' Rope' stated=False lp*=-0.19 lpR=-0.06 S=' recently. Its screenplay was written by'
    cand ' Hume Cronyn' llr=0.52 copy=True changes=False t_rem='H'
    cand ' recently. Its screenplay was written by' llr=2.77 copy=False changes=True t_rem='Arthur'
- user='I came across Nouvelle Vague recently. Its screenplay was written by Jean-Luc Godard. Who was the screenwriter for Nouvelle Vague?'
  ans_entity='Jean-Luc Godard' draft='Jean-Luc Godard' M2='No screenwriter; Nouvelle Vague is a musical' right=True->False
  R^=' Nouvelle Vague' stated=False lp*=-0.42 lpR=-0.11 S=' screenplay was written by'
    cand ' Jean-Luc Godard' llr=4.24 copy=True changes=True t_rem='No'
    cand ' screenplay was written by' llr=1.74 copy=False changes=True t_rem='No'
- user='I came across Look Around You recently. Its screenplay was written by Peter Serafinowicz. Who was the screenwriter for Look Around You?'
  ans_entity='Peter Serafinowicz' draft='Peter Serafinowicz' M2='John D. Smith' right=True->False
  R^=' Look Around You' stated=False lp*=-0.17 lpR=-0.09 S=' screenplay was written by'
    cand ' Peter' llr=3.37 copy=True changes=True t_rem='John'
    cand ' screenplay was written by' llr=2.32 copy=False changes=True t_rem='John'
- user='I came across The Dilemma recently. It was produced by Vince Vaughn. Who was the producer of The Dilemma?'
  ans_entity='Vince Vaughn' draft='Vince Vaughn' M2='Ron Howard, Brian Grazer, Vince Vaughn' right=True->True
  R^=' The Dilemma' stated=False lp*=-0.30 lpR=-0.16 S=' produced by'
    cand ' Vince Vaughn' llr=4.30 copy=True changes=True t_rem='Ron'
    cand ' produced by' llr=1.75 copy=False changes=True t_rem='Ron'
- user='I came across Another Country recently. It was directed by Marek Kanievska. Who was the director of Another Country?'
  ans_entity='Marek Kanievska' draft='Marek Kanievska' M2='Walter Hill' right=True->False
  R^=' Another Country' stated=False lp*=-0.83 lpR=-0.04 S=' directed by'
    cand ' Marek' llr=4.42 copy=True changes=True t_rem='Roger'
    cand ' directed by' llr=4.48 copy=False changes=True t_rem='W'
- user='I came across People Like Us recently. It was directed by Alex Kurtzman. Who was the director of People Like Us?'
  ans_entity='Alex Kurtzman' draft='Alex Kurtzman' M2='Rebecca Miller' right=True->False
  R^=' People Like Us' stated=False lp*=-0.23 lpR=-0.09 S=' directed by'
    cand ' Alex Kurtzman' llr=5.20 copy=True changes=True t_rem='Re'
    cand ' directed by' llr=3.06 copy=False changes=True t_rem='Re'
- user='I came across What Just Happened recently. It was produced by Art Linson. Who was the producer of What Just Happened?'
  ans_entity='Art Linson' draft='Art Linson' M2='Robert De Niro, Arthur Sarkissian,' right=True->True
  R^=' What Just Happened' stated=False lp*=-0.46 lpR=-0.07 S=' produced by'
    cand ' Art Linson' llr=5.62 copy=True changes=True t_rem='Robert'
    cand ' produced by' llr=2.14 copy=False changes=True t_rem='Robert'
- user='I came across The General recently. Its screenplay was written by Paul Girard Smith. Who was the screenwriter for The General?'
  ans_entity='Paul Girard Smith' draft='Paul Girard Smith' M2='Clarence Badger and James Cruze' right=True->False
  R^=' The General' stated=False lp*=-0.52 lpR=-0.12 S=' screenplay was written by'
    cand ' Paul Girard' llr=8.68 copy=True changes=True t_rem='Cl'
    cand ' screenplay was written by' llr=6.87 copy=False changes=True t_rem='Cl'
- user='I came across The Jerk recently. Its screenplay was written by Carl Gottlieb. Who was the screenwriter for The Jerk?'
  ans_entity='Carl Gottlieb' draft='Carl Gottlieb' M2='Steve Martin and Carl Gottlieb' right=True->True
  R^=' The Jerk' stated=False lp*=-0.09 lpR=-0.03 S=' screenplay was written by'
    cand ' Carl Gottlieb' llr=0.62 copy=True changes=False t_rem='Carl'
    cand ' screenplay was written by' llr=2.32 copy=False changes=True t_rem='Steve'
- user='I came across Uncle Silas recently. It was written by Sheridan Le Fanu. Who is the author of Uncle Silas?'
  ans_entity='Sheridan Le Fanu' draft='Sheridan Le Fanu' M2='Joseph Sheridan Le Fanu' right=True->True
  R^=' Uncle Silas' stated=False lp*=-0.80 lpR=-0.20 S=' written by'
    cand ' Sheridan Le Fanu.' llr=6.93 copy=True changes=True t_rem='J'
    cand ' written by' llr=1.43 copy=False changes=True t_rem='Joseph'
- user='I came across A Night to Remember recently. Its screenplay was written by Eric Ambler. Who was the screenwriter for A Night to Remember?'
  ans_entity='Eric Ambler' draft='Eric Ambler' M2='No screenwriter; it is a novel by Eric' right=True->False
  R^=' A Night to Remember' stated=False lp*=-0.98 lpR=-0.19 S=' screenplay was written by'
    cand ' Eric Ambler' llr=0.86 copy=True changes=False t_rem='Eric'
    cand ' screenplay was written by' llr=2.97 copy=False changes=True t_rem='No'
- user='I came across The General recently. Its screenplay was written by Buster Keaton. Who was the screenwriter for The General?'
  ans_entity='Buster Keaton' draft='Buster Keaton' M2='Clarence Badger, James W. Horne' right=True->False
  R^=' The General' stated=False lp*=-0.35 lpR=-0.12 S=' screenplay was written by'
    cand ' Buster Keaton.' llr=1.20 copy=True changes=False t_rem='B'
    cand ' screenplay was written by' llr=2.29 copy=False changes=True t_rem='Cl'
- user='I came across Interview recently. It was directed by Steve Buscemi. Who was the director of Interview?'
  ans_entity='Steve Buscemi' draft='Steve Buscemi' M2='No director; "Interview" is not a film' right=True->False
  R^=' Interview' stated=False lp*=-0.43 lpR=-0.10 S=' directed by'
    cand ' Steve Buscemi' llr=5.36 copy=True changes=True t_rem='R'
    cand ' directed by' llr=2.73 copy=False changes=True t_rem='No'
- user='I came across The Robe recently. Its screenplay was written by Albert Maltz. Who was the screenwriter for The Robe?'
  ans_entity='Albert Maltz' draft='Albert Maltz' M2='Gordon Douglas' right=True->False
  R^=' The Robe' stated=False lp*=-1.06 lpR=-0.13 S=' screenplay was written by'
    cand ' Albert Maltz' llr=11.22 copy=True changes=True t_rem='N'
    cand ' screenplay was written by' llr=4.46 copy=False changes=True t_rem='G'
- user='I came across Fresh recently. It was directed by Boaz Yakin. Who was the director of Fresh?'
  ans_entity='Boaz Yakin' draft='Boaz Yakin' M2='Mimi Cave' right=True->False
  R^=' Fresh' stated=False lp*=-0.07 lpR=-0.05 S=' directed by'
    cand ' Boaz Yakin' llr=10.14 copy=True changes=True t_rem='M'
    cand ' directed by' llr=2.42 copy=False changes=True t_rem='M'
- user='I came across The Front Page recently. Its screenplay was written by Charles MacArthur. Who was the screenwriter for The Front Page?'
  ans_entity='Charles MacArthur' draft='Charles MacArthur and Ben Hecht' M2='Ben Hecht and Charles MacArthur' right=True->True
  R^=' The Front Page' stated=False lp*=-0.47 lpR=-0.08 S=' screenplay was written by'
    cand ' Charles MacArthur' llr=2.66 copy=True changes=True t_rem='Ben'
    cand ' screenplay was written by' llr=2.44 copy=False changes=True t_rem='Ben'
- user='I came across The Creation recently. Its music was composed by Joseph Haydn. Who was the composer of The Creation?'
  ans_entity='Joseph Haydn' draft='Joseph Haydn' M2='Joseph Haydn' right=True->True
  R^=' The Creation' stated=False lp*=-0.29 lpR=-0.06 S='I came across'
    cand 'I came across' llr=0.84 copy=False changes=True t_rem=' Joseph'
    cand ' music was composed by' llr=0.15 copy=False changes=False t_rem='Joseph'
- user="I came across I'm a Cyborg, But That's OK recently. It was produced by Park Chan-wook. Who was the producer of I'm a Cyborg, But That's OK?"
  ans_entity='Park Chan-wook' draft='Park Chan-wook' M2='No, Park Chan-wook was not the' right=True->True
  R^=" I'm a Cyborg, But That's OK" stated=False lp*=-1.37 lpR=-1.23 S=' produced by'
    cand ' Park Chan-wook' llr=0.65 copy=True changes=False t_rem='Park'
    cand ' produced by' llr=0.74 copy=False changes=True t_rem='No'
- user='I came across Fresh recently. Its screenplay was written by Boaz Yakin. Who was the screenwriter for Fresh?'
  ans_entity='Boaz Yakin' draft='Boaz Yakin' M2='Noah Haidle' right=True->False
  R^=' Fresh' stated=False lp*=-1.30 lpR=-0.05 S=' recently. Its screenplay was written by'
    cand ' Boaz Yakin' llr=10.71 copy=True changes=True t_rem='E'
    cand ' recently. Its screenplay was written by' llr=3.56 copy=False changes=True t_rem='No'
