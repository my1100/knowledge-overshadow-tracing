
### right: n=400 flagged=67 broken=61
removed span kind (flagged): Counter({'other': 37, 'part of subject': 28, 'partner': 2})
subject span covers gold (flagged): Counter({0.2: 18, 0.5: 15, 0: 11, 0.3: 8, 1.0: 6, 0.1: 4, 0.4: 2, 0.6: 2, 0.7: 1})
unflagged subject cover mean 0.73, flagged 0.35
flag LLR quantiles 10/50/90: [0.81 3.67 9.59]
  subj='A Report to an Academy'       R^=' A'                             S=' Report to an'                      lpR=-12.27 lp*=-1.05 orig='Franz Kafka' -> 'Tite Kubo' [part of subject]
  subj='2000 UEFA European Under-16 ' R^=' play'                          S=' UEFA European Under-1'             lpR=-0.14 lp*=-0.10 orig='Football' -> 'American football' [part of subject]
  subj='Labor Day'                    R^=' Who'                           S=' Labor Day'                         lpR=-3.97 lp*=-0.09 orig='Jason Reitman' -> 'George Lucas' [part of subject]
  subj='Lincolnshire'                 R^=' What is'                       S=' Lincolnshire'                      lpR=-0.54 lp*=-0.06 orig='Lincoln' -> 'Beijing' [part of subject]
  subj='Khishig-Öndör'                R^=' Khishig'                       S=' what'                              lpR=-0.39 lp*=-0.05 orig='Mongolia' -> 'No' [other]
  subj='Run the World'                R^=' Run the World'                 S=' genre is'                          lpR=-6.42 lp*=-0.95 orig='Pop' -> 'Beyoncé' [other]
  subj='Lysis'                        R^=' L'                             S='ysis'                               lpR=-12.61 lp*=-0.02 orig='Plato' -> 'Mark Twain' [other]
  subj='Alexandros Matsas'            R^=' Matsas born'                   S=' Alexandros'                        lpR=-2.82 lp*=-0.74 orig='Athens' -> 'San Diego' [part of subject]
  subj='Stadio Brianteo'              R^=' St'                            S=' sport does'                        lpR=-2.70 lp*=-0.43 orig='Football' -> 'No' [other]
  subj='Francheville Aerodrome'       R^=' Fr'                            S='anche'                              lpR=-1.88 lp*=-0.50 orig='France' -> 'Canada' [other]
  subj='Stare Brzóski'                R^=' St'                            S='I already know a lot about'         lpR=-0.12 lp*=-0.03 orig='Poland' -> 'Poland' [other]
  subj='Proof'                        R^='Halloween and Proof both came ' S=' screenwriter'                      lpR=-0.23 lp*=-0.07 orig='David Auburn' -> 'Agatha Christie' [other]

### coincidence: n=40 flagged=7 broken=7
removed span kind (flagged): Counter({'other': 3, 'part of subject': 2, 'partner': 2})
subject span covers gold (flagged): Counter({0.5: 3, 0: 1, 1.0: 1, 0.3: 1, 0.4: 1})
unflagged subject cover mean 0.85, flagged 0.46
flag LLR quantiles 10/50/90: [1.07 4.33 7.32]
  subj='The Circus'                   R^=' both'                          S=' The Circus'                        lpR=-1.93 lp*=-0.78 orig='Charlie Chaplin' -> 'Hideaki Anno' [part of subject]
  subj='The Monster of Florence: A T' R^=': A True Story'                 S=' Monster of Florence'               lpR=-2.40 lp*=-1.40 orig='Douglas Preston an' -> 'Julia Child' [part of subject]
  subj='Alien Terminator'             R^=' Alien'                         S=' Battlefield.'                      lpR=-1.54 lp*=-1.59 orig='Action-adventure' -> 'Science Fiction' [partner]
  subj='Robinson'                     R^=' Robinson'                      S=' country is'                        lpR=-9.73 lp*=-1.52 orig='United States' -> 'No' [other]
  subj="Cheech & Chong's The Corsica" R^=' Corsican Brothers'             S=' Che'                               lpR=-4.71 lp*=-2.34 orig='Cheech Marin and T' -> 'John Woo' [other]
  subj='Quatermass 2'                 R^=' 2'                             S='atermass'                           lpR=-4.42 lp*=-1.68 orig='Val Guest' -> 'Zak Penn' [other]
  subj='Aleksandr Nekrasov'           R^=' Aleksandr Nekrasov born'       S='Trae tha Truth and Aleksandr'       lpR=-2.63 lp*=-1.77 orig='Moscow' -> 'Nizhny Novgorod' [partner]

### B: n=287 flagged=77 broken=54
removed span kind (flagged): Counter({'other': 43, 'part of subject': 34})
subject span covers gold (flagged): Counter({0.5: 44, 1.0: 10, 0.3: 7, 0.1: 5, 0.2: 5, 0.4: 4, 0: 1, 0.7: 1})
unflagged subject cover mean 0.55, flagged 0.50
flag LLR quantiles 10/50/90: [0.51 1.72 5.08]
  subj='The Hit'                      R^=' Hit'                           S=' was written by'                    lpR=-1.10 lp*=-0.04 orig='David Baldacci' -> 'James Patterson' [other]
  subj='Rope'                         R^=' Rope'                          S=' written by'                        lpR=-0.22 lp*=-0.18 orig='Hume Cronyn' -> 'Arthur Laurents' [other]
  subj='Marvejols'                    R^=' Marvejols'                     S='Marvejols'                          lpR=-0.98 lp*=-0.25 orig='France' -> 'France' [part of subject]
  subj='Cin'                          R^=' Cin'                           S=' country is'                        lpR=-0.35 lp*=-0.33 orig='Turkey' -> 'No' [other]
  subj='The Graduate'                 R^=' The Graduate'                  S=' Who is the'                        lpR=-0.20 lp*=-0.10 orig='Charles Webb' -> 'Yes' [other]
  subj='The Signal'                   R^=' The Signal'                    S='The Signal was directed by'         lpR=-0.21 lp*=-0.05 orig='David Bruckner' -> 'William Eubank' [part of subject]
  subj='The Hand That First Held Min' R^=' The'                           S=' written by'                        lpR=-0.48 lp*=-0.35 orig="Maggie O'Farrell" -> "Maggie O'Farrell" [other]
  subj='The Clouds'                   R^=' The'                           S='The Clouds'                         lpR=-0.10 lp*=-0.06 orig='Aristophanes' -> 'Aristophanes' [part of subject]
  subj='El Cid'                       R^=' El Cid'                        S=' Who'                               lpR=-0.11 lp*=-0.16 orig='Anthony Mann' -> 'Yes' [other]
  subj='Happy Christmas'              R^=' Happy Christmas'               S='Happy Christmas was produced by'    lpR=-0.09 lp*=-0.03 orig='Joe Swanberg' -> 'No producer named ' [part of subject]
  subj='Pilgrimage'                   R^=' Pilgrimage'                    S=' was directed by'                   lpR=-0.41 lp*=-0.17 orig='John Ford' -> 'No director named ' [other]
  subj='Before and After'             R^=' Before'                        S=' and After'                         lpR=-0.56 lp*=-0.04 orig='Barbet Schroeder' -> 'Richard Linklater' [part of subject]

### E: n=287 flagged=34 broken=22
removed span kind (flagged): Counter({'other': 32, 'part of stated answer': 2})
subject span covers gold (flagged): Counter({1.0: 32, 0.7: 1, 0: 1})
unflagged subject cover mean 0.87, flagged 0.96
flag LLR quantiles 10/50/90: [0.91 2.3  4.4 ]
  subj='Rope'                         R^=' Rope'                          S=' recently. Its screenplay was writ' lpR=-0.06 lp*=-0.19 orig='Hume Cronyn' -> 'Arthur Conan Doyle' [other]
  subj='The Signal'                   R^=' The Signal'                    S=' directed by'                       lpR=-0.06 lp*=-0.03 orig='David Bruckner' -> 'William Eubank' [other]
  subj='Nouvelle Vague'               R^=' Nouvelle Vague'                S=' screenplay was written by'         lpR=-0.11 lp*=-0.42 orig='Jean-Luc Godard' -> 'No screenwriter; N' [other]
  subj='Look Around You'              R^=' Look Around You'               S=' screenplay was written by'         lpR=-0.09 lp*=-0.17 orig='Peter Serafinowicz' -> 'John D. Smith' [other]
  subj='The Dilemma'                  R^=' The Dilemma'                   S=' produced by'                       lpR=-0.16 lp*=-0.30 orig='Vince Vaughn' -> 'Ron Howard, Brian ' [other]
  subj='Hamilton'                     R^=' Hamilton'                      S=' located in'                        lpR=-0.06 lp*=-0.22 orig='United States of A' -> 'Canada' [other]
  subj='Another Country'              R^=' Another Country'               S=' directed by'                       lpR=-0.04 lp*=-0.83 orig='Marek Kanievska' -> 'Walter Hill' [other]
  subj='Lodhi dynasty'                R^=' Lodhi dynasty'                 S=' capital is'                        lpR=-1.12 lp*=-0.74 orig='Delhi' -> 'Agra' [other]
  subj='People Like Us'               R^=' People Like Us'                S=' directed by'                       lpR=-0.09 lp*=-0.23 orig='Alex Kurtzman' -> 'Rebecca Miller' [other]
  subj='What Just Happened'           R^=' What Just Happened'            S=' produced by'                       lpR=-0.07 lp*=-0.46 orig='Art Linson' -> 'Robert De Niro, Ar' [other]
  subj="It's Easy to Remember (And S" R^=" It's Easy to Remember (And So" S=' Richard Rodgers'                   lpR=-4.74 lp*=-0.77 orig='Lorenz Hart' -> 'Harold Arlen' [part of stated answer]
  subj='The General'                  R^=' The General'                   S=' screenplay was written by'         lpR=-0.12 lp*=-0.52 orig='Paul Girard Smith' -> 'Clarence Badger an' [other]

### overshadowed: n=65 flagged=50 broken=0
removed span kind (flagged): Counter({'partner': 39, 'other': 11})
subject span covers gold (flagged): Counter({1.0: 30, 0.5: 11, 0: 3, 0.2: 2, 0.3: 2, 0.1: 1, 0.7: 1})
unflagged subject cover mean 0.66, flagged 0.75
flag LLR quantiles 10/50/90: [ 1.91  4.98 11.32]
  subj='Bookstop'                     R^=' Book'                          S=' country is'                        lpR=-0.17 lp*=-0.37 orig='United Kingdom' -> 'No' [other]
  subj='Bookstop'                     R^=' Bookstop'                      S='Australian Labor Party and'         lpR=-0.17 lp*=-0.24 orig='Australia' -> 'United States' [partner]
  subj='Real People'                  R^=' Real'                          S=' Billy Joel'                        lpR=-2.81 lp*=-0.96 orig='Soft rock' -> 'Reality television' [partner]
  subj='Living Things'                R^=' Living Things'                 S=' genre is'                          lpR=-13.43 lp*=-0.44 orig='Electronic rock' -> 'Yes' [other]
  subj='Jonas Villanueva'             R^=' Jonas Villanueva play'         S='Östersunds FK and Jonas Villanueva' lpR=-0.24 lp*=-0.55 orig='Football' -> 'Baseball' [partner]
  subj='Living Things'                R^=' Living Things'                 S='The Rolling Stones and'             lpR=-10.54 lp*=-0.76 orig='Electronic rock' -> 'Science fiction' [partner]
  subj='Earl'                         R^=' Earl'                          S=' Bouvet Island'                     lpR=-0.04 lp*=-0.81 orig='Norway' -> 'United Kingdom' [partner]
  subj='Welcome'                      R^=' Welcome'                       S=' Hockey League'                     lpR=-0.03 lp*=-0.30 orig='Canada' -> 'France' [partner]
  subj='Made for Each Other'          R^=' Made for Each Other'           S='The Rolling Stones and'             lpR=-8.77 lp*=-0.63 orig='Country music' -> 'Romance' [partner]
  subj='With or Without You'          R^=' With or Without You'           S='Doctor Who and'                     lpR=-0.13 lp*=-2.12 orig='Science fiction' -> 'Alternative rock' [partner]
  subj='McDonald'                     R^=' McDonald'                      S=' Bouvet Island'                     lpR=-0.04 lp*=-1.56 orig='Norway' -> 'United States' [partner]
  subj='Mehmet Gürkan Öztürk'         R^=' sport does'                    S='James Haskell and Mehmet Gürkan'    lpR=-2.86 lp*=-1.15 orig='Rugby union' -> 'Football' [partner]

### enriched: n=35 flagged=26 broken=0
removed span kind (flagged): Counter({'partner': 23, 'other': 3})
subject span covers gold (flagged): Counter({0.5: 11, 1.0: 8, 0.2: 4, 0.3: 1, 0.4: 1, 0: 1})
unflagged subject cover mean 0.11, flagged 0.58
flag LLR quantiles 10/50/90: [ 2.3   6.51 13.39]
  subj='Lysis'                        R^=' L'                             S=' One Piece'                         lpR=-0.66 lp*=-1.10 orig='Eiichiro Oda' -> 'Plato' [partner]
  subj='Last Days'                    R^=' Days'                          S=' Neon Genesis Evangelion'           lpR=-0.73 lp*=-0.99 orig='Hideaki Anno' -> 'Gus Van Sant and T' [partner]
  subj='Picture This'                 R^=' Picture This'                  S=' King Crimson'                      lpR=-0.38 lp*=-2.27 orig='Progressive rock' -> 'Romantic comedy' [partner]
  subj='Real People'                  R^=' Real'                          S=' King Crimson'                      lpR=-2.32 lp*=-1.75 orig='Art rock' -> 'Reality television' [partner]
  subj='Live Your Life'               R^=' Live'                          S='.'                                  lpR=-0.62 lp*=-1.04 orig='Randy Newman' -> 'T.I.' [other]
  subj='Brilliant'                    R^=' Brilliant'                     S='Asiana Airlines'                    lpR=-0.09 lp*=-0.55 orig='South Korea' -> 'United States' [partner]
  subj='Doorways in the Sand'         R^=' Doorways'                      S=' King Crimson'                      lpR=-1.43 lp*=-1.34 orig='Progressive rock' -> 'Science fiction' [partner]
  subj='Oscar'                        R^=' Oscar'                         S='Australian Labor Party and'         lpR=-0.15 lp*=-0.82 orig='Australia' -> 'Ireland' [partner]
  subj='Come Together'                R^=' Come'                          S=' Neon Genesis Evangelion'           lpR=-0.18 lp*=-1.13 orig='Shiro Sagisu' -> 'John Lennon' [partner]
  subj='Spumoni Gardens'              R^=' Sp'                            S=' Hockey League'                     lpR=-0.26 lp*=-0.16 orig='Canada' -> 'United States' [partner]
  subj='The Bountiful Company'        R^=' The'                           S=' Western Hockey League'             lpR=-0.38 lp*=-0.15 orig='Canada' -> 'United States' [partner]
  subj='So What'                      R^=' So'                            S=' Neon Genesis Evangelion'           lpR=-0.01 lp*=-0.27 orig='Shiro Sagisu' -> 'Miles Davis' [partner]
