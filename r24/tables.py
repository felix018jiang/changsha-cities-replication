from evidence import *
from supplement_priority import notice_rows
M={};S={}
def add(d,n,title,header,rows,width,note):
 assert len(width)==len(header.split('|')) and all(len(t)==len(width) for t in rows),n
 d[n]=(title,header.split('|'),rows,width,note)
def vals(keys):return [tag(*k.split(':')) for k in keys.split()]
def col(pre,items):return vals(' '.join(pre+x for x in items.split()))
def kv(n,title,rows,note):add(S,n,title,'Test|Quantity|Interpretation',rows,[32,18,50],note)
add(M,1,'Decisions, populations and commitments in the three comparisons','Design|I   Changsha living circles|II   Municipal territories|III   Public facilities',[
 ['Units','{circles} circles in {districts} districts. Residence determines the district credited.','{cities:word} municipalities. Settlement classes use a 1 km grid. Recruitment uses 2 km squares.','Management areas in Nanchang County and subdistricts in the Wuhan development zone.'],
 ['Priority','Z lacks all four services on foot. M is a sensitivity test.','M lacks a walkable meal site. Sole options use the entire register.','Institutions with recorded visits. Neither residential group is inferred.'],
 ['Pool','{C} candidates from {places} listings. Separate pool of {st0count} care stations.','Half of each spatially screened municipal register in each draw.','{ncAlln} operating canteens in April and {whn} disclosed Wuhan facilities.'],
 ['Review','Missing type sets the list length. Compare priority count, grouped scores, individual scores and nominations.','Grouped and individual scores or district nominations. Review share {L}/{C}.','Rank by earlier volume, area group or nomination in the county. Enumerate both rosters.'],
 ['Budget','Up to {K} openings. The example uses {L} reviews.','Opening share {K}/{C}, rounded separately from reviews.','Retain {ncGn} county or {whk} Wuhan names. No simulated openings.'],
 ['Test','Higher paired total and higher district minimum, then any single refusal.','{municipalPct}% of open total plus district and pooled rural floors.','All areas and {countyPct}% of best same-size volume. County test also requires a scored contributor.']
],[15,29,28,28],'Open review relaxes the invitation limit alone. Published visits measure service occasions. The county township comparison uses separate rural subsidy rosters.')
add(M,2,'District nominations under local and common minimum gains','Municipality|Local rate|Local passes|Common passes|Repairable|Open failures',
 [[c]+[tag(c+'local','2'),tag(c+'Ninitial')+' / '+tag(c+'positive')]+col(c,'passes can_relist open_fails') for c in cities],
 [23,13,18,16,15,15],'Local rate is the median positive minimum per thousand unserved residents. Common passes, failures resolved by changing invitations and failures with all candidates partition the same {draws} draws per city at a rate of two per thousand. The total requirement stays at {municipalPct}% of the open maximum.')
add(S,1,'Full-register access in the Changsha planning area','Residential group|Older residents|No service|Share of group',
 [['All circles','{total}','{depr}','{deprivation:1}%'],['Dongjing (Changsha)','{djpop}','{djz}','{djpct:1}%'],['Chilinglu','{clpop}','{clz}','{clpct:1}%']],[35,22,20,23],
 'The last two rows are examples within the first. Among {passcir} circles where all types reach someone, {hidden} people lack all four services. Weights are summed before rounding. The mapped examples have the largest such populations among passing circles.')
add(S,2,'Where a different selection can remedy a district omission','Search|All gain|Can switch|List excludes|Total',
 [['Missing type']+col('A','fit switch blocked')+['{draws}'],['Priority count']+col('B','fit switch blocked')+['{draws}']],[28,15,19,22,16],
 'Among {pairs} pairs omitting Furong alone, a switch is possible only under the missing-type rule in {left}, only under priority count in {right}, under both in {both} and under neither in {neither}. A switch requires some gain in each district, with no constraint on the total. Both rules review the same number of premises within each draw.')
add(S,3,'What changes when the draw is pooled','Sample and criterion|Draws|Grouped|Individual|Nominations|Open',
 [[lab+' · '+cap,tag(s+j)]+[tag(s+m+t) for m in 'GDNO'] for s,lab in [('s','Stratified'),('p','Pooled')] for cap,j,t in [('All','n','all'),('Opposing gains','conf','split'),('Positive floor','pos','yes'),('Any refusal','pos','safe')]],
 [29,10,15,15,19,12],
 'The first three rows of each series test a common plan for both targets. The last row retests the positive subset after any one loss. The median review budget changes from {smed} to {pmed}. In the separate whole-circle reach test, priority-count screening permits a positive district minimum in {sRank} stratified and {pRank} pooled draws. Individual screening permits it in {sInd} and {pInd}. This last comparison uses the earlier whole-group stopping rule and tests no total target.')
add(S,4,'Changing membership with the original commitment fixed','Assignment|Passing lists|Comparisons',
 [['Shared buffers','{old}','{sconf}'],['Nearest circle with original order','{fixed}','{sconf}'],['Nearest circle with new order','{rescored}','{sconf}'],['Individual ranking','{sDsplit}','{sconf}']],[53,24,23],
 'A single assignment with rescoring gains {wins} solutions and loses {loss} relative to shared eligibility. Shared addresses enter review only once. An earlier group can consume a place that could have gone to a new address elsewhere.')
add(S,5,'Independent care stations under possible meal-site overlap','Possible matches|Removed|Candidates|Reviews|Grouped|Individual|Nominated',
 [[tag('st'+str(j)+q) for q in ['proxy','removed','count','review','G','D','N']] for j in range(3)],[16,13,15,12,14,15,15],
 'The last three columns count successes in a single configuration for each baseline. Each row rebuilds both benchmarks after treating potential address matches as existing supply. The largest correction removes {st2removed} stations and leaves an individual list whose final place can be exchanged to include a stronger option for Yuelu. The independent screening required separation from known meal venues and suitability for community care.')
add(S,6,'Single refusals and the administrative reach of review','Rule|Initial pass|Protected|Lost after a refusal',
 [[label,tag('s'+k+'yes'),tag('s'+k+'safe'),tag('loss'+k)] for k,label in zip('GDNO',['Grouped','Individual','District nominations','Open review'])],[34,19,20,27],
 'Of {frag} vulnerable nomination lists, {edits} can be protected through revision and {unchange} cannot. For the former the minimum replacement count ranges from {edlo} to {edhi}, with median {edmed}. In separate searches for the first feasible review length, the medians are {twoindividual} addresses individually and {twoalternative} in groups. The first feasible length can exceed the assigned review budget.')
kv(7,'Rural representation within the original footprint',[
 ['No rural gain required','{runone} / {rutwo}','Both district and total commitments can be met while avoiding rural gains.'],
 ['Pooled rural minimum','{ruthree} / {rutwo}','The district rate can also be guaranteed to rural residents collectively.'],
 ['Concentration possible','{ruone} / {ruthree}','One district can receive all rural gains.'],
 ['Every rural group gains','{ruall_positive} / {ruthree}','Some improvement reaches all {rusmallest:word} districts with rural need.'],
 ['Both extremes feasible','{ruextremes} / {ruthree}','The city can choose concentration or dispersion.'],
 ['Rate in every rural group','{rueach} / {ruthree}','Each group attains the same minimum separately.']],
 'These overlapping tests allow any candidate to open within the original budget. The last requirement is stronger than positive representation. Reserving a first rural nomination with walking scores achieves positive representation in {Walkall_six} of {ruall_positive} feasible draws.')
add(S,8,'Municipal stocks, budgets and outcomes at the local rural floor','Municipality|Sites|Pool|Review|Openings|Positive|Nom.|All',
 [[c]+col(c,'locations candidates reviews openings positive Ninitial Oinitial') for c in cities],[22,11,10,11,13,12,10,11],
 'Sites are distinct registered locations after checks. Pool is the candidate count per draw. The final two columns count successes under nominations and unrestricted review among draws with positive local minima. Grouped and individual searches both fail throughout. All cities use the same total fraction. The positive denominator varies with the ability to serve every district.')
add(S,9,'The denominator behind persistent omission','Settlement|All older|One option|Omitted|Of one (%)|Of all (%)|None (%)',
 [[name]+col(g+'d','older one omitted sole_pct:2 all_pct:2 no_option_pct:2') for name,g in zip(['Centres','Towns','Rural'],['urban','town','rural'])],[17,16,15,13,13,13,13],
 'Of one divides the omitted weight by the weight with exactly one option. Of all uses all older residents in that settlement class. None measures complete absence of walking access. Totals pool weights before division. The middle class includes semi-dense settlements. Small residual water cells are outside these three classes.')
add(S,10,'When a change of score reaches Qiaokou','Scoring rule|Offered|Grouped|Individual|Nominated|Median rank',
 [[z]+col(k+'Q','n G D N rank') for z,k in [('Direct','air'),('Network','walk')]],[24,13,15,15,17,16],
 'Offered means available as a candidate. Wangcheng receives {airQquota} nominations. Qiaokou is the sole option for {airQsole} older residents. With the district and total commitments alone, an exchange is feasible in {qreplace} draws. Across all cities {still} sites are omitted under both scoring rules. The {rescued} admissions and {lost} new omissions leave {net} persistently omitted under network scoring.')
add(S,11,'Names, priority and the order of district allocations','Municipality|Named|Matched|Changed lists|Gains|Losses|Net range',
 [[c]+col(c,'names located changed won lost')+[tag(c+'min_change')+' to '+tag(c+'max_change')] for c in ['Changsha','Wuhan']],[20,11,14,15,11,10,19],
 'We reserve reviews for matched names within the same jurisdiction and reallocate the remainder by district. Gains and losses use the original code order and local target. The range rotates the first recipient of an extra place. Published designations do not establish actual service boundaries. See R36 and R39.')
kv(12,'Administrative and network sensitivity',[
 ['Wuhan reporting unit','{zonesuccess} / {zonepositive}','Open successes after expanding to {zoneN:word} subdistricts. Only {zonemandatory} require gains in the original Hannan area.'],
 ['Connection to street','{hn100site_link:2} m','The modelled connector at Biguiyuan crosses the shorter cap in Fig. S4.'],
 ['Jinxian returns','{jxDirectinitial} vs {jxWalkinitial}','After a rural reserve and individual ranking, replace two invitations by direct or walking reach respectively. Each series uses {jxWalkn} draws.'],
 ['Population condition','{cutCentreeligible} / {cutCentresites}','Changsha sites retaining at least {cutCentrethreshold} older residents within walking reach. A strict version of the indicative pilot criterion in R31.'],
 ['Retention of access','{cutCentreretained:1}% vs {cutRuralretained:1}%','Share of previously covered older residents retaining a site in centres and rural areas respectively.'],
 ['Longer rural walk','{longinitial} / {draws}','At the longer standard, open review meets all targets in this many Changsha draws. Only {longrobust} survive a refusal.']],
 'These tests change different assumptions. The population criterion is a sensitivity test, not an assertion that every locality enforces such a rule. The rural extension recalculates the baseline and commitments.')
add(S,13,'County lists by recruitment rule and institutional history','First-quarter rule|Places|Visits|Areas|Assessed areas',
 [[lab]+col('nc'+m,'n volume areas scored') for m,lab in zip(['G','D','N','All'],['Area grouping','Individual volume','Area nominations','Full April roster'])],[34,12,17,14,23],
 'Visits are the third-quarter subsidised totals on the selected sites. An assessed area needs a positive contributor with a September score. Among {nosubsets} lists the volume threshold is {nomin_total} visits, calculated from the best {ncGn:word}-site total of {nofull_best}. The unrestricted count of {noachievable} falls to {pastachievable} with any prior listing and {historyachievable} with complete prior scores. A single exception to the latter restores {historyplans} qualifying lists. Sources R17, R20, R21, R24, R25 and R27.')
add(S,14,'County institutions in the municipal network and rural notices','Test|Starting point|Comparison|Interpretation',[
 ['District nominations','{julyNinitial}','{julyNretained}','Municipal passes before and after withholding inactive offers.'],
 ['Open review','{julyOinitial}','{julyOretained}','Same draws, fixed baseline and original commitments.'],
 ['Residents with only inactive options','{julyonly}','{julybefore}','Numerator and population with any walking access in the county.'],
 ['Earlier rural roster','{rslots0} of {rpool0}','{town0Gmin_towns} / {town0Dmin_towns} / {town0Nmin_towns}','Last quarter of 2025 to second quarter of 2026.'],
 ['Later rural roster','{rslots1} of {rpool1}','{town1Gmin_towns} / {town1Dmin_towns} / {town1Nmin_towns}','First to third quarter of 2026.']],[26,19,19,36],
 'The last two rows count recurring townships under grouping, individual ranking and nomination in that order. Each comparison uses strict names and is stable across tied ranks. Absence from a notice is not evidence of closure. R18–R19, R22–R23 and R26 provide the rural notices and field assessment.')
add(S,15,'Matched facilities in the Wuhan development zone','Canteen|Subdistrict|Older residents|Approved visits',
 [[lab,area,tag(k+'walk'),tag(k+'volume')] for k,lab,area in [('WH04','Biguiyuan','Dongjing Subdistrict (Wuhan)'),('WH10','WH10','Junshan'),('WH07','WH07','Junshan'),('WH15','WH15','Zhuanyang'),('WH13','WH13','Zhuankou')]],[21,36,20,23],
 'The full notice includes meal points. Of {whlists} lists retaining {whk} of {whn} institutions, {whjoint} cover all {whgeographic_units:word} subdistricts and retain {whpercent}% of the best total of {whevents_best}. Without Biguiyuan only {WH04max_area:word} subdistricts have a positive record. Without Xiaojunshan the best total falls to {WH09max_volume}. These maxima concern different constraints. Sources R32–R34.')
