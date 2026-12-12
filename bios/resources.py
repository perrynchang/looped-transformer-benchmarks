"""Locally authored vocabulary and templates, not the authors' released data.

Names are combinatorial fictional identities. Institution and employer labels are
fictional for this experiment, regardless of any incidental real-world overlap.
Cities are place labels; employer-to-city assignments are synthetic.
"""


def entries(text: str) -> list[str]:
    return [item.strip() for item in text.strip().split("|")]


GIVEN_NAMES = entries("""
Aaron | Abigail | Adam | Adrian | Aidan | Alan | Albert | Alex |
Alice | Allison | Amanda | Amelia | Amy | Andrew | Angela | Anna |
Anthony | Arthur | Audrey | Austin | Ava | Barbara | Benjamin | Beth |
Blake | Brandon | Brian | Brooke | Caleb | Cameron | Carla | Caroline |
Casey | Catherine | Charles | Charlotte | Chloe | Clara | Colin | Connor |
Daisy | Daniel | David | Dean | Diana | Dylan | Edward | Eleanor |
Elena | Eli | Elizabeth | Ella | Emily | Emma | Eric | Ethan |
Eva | Evelyn | Felix | Fiona | Gabriel | Gavin | George | Grace |
Hannah | Harper | Hazel | Henry | Holly | Ian | Iris | Isaac |
Isabel | Jack | Jacob | James | Jane | Jason | Julia | Julian |
June | Kate | Katherine | Kevin | Laura | Leah | Leo | Liam |
Lily | Logan | Lucas | Lucy | Luke | Lydia | Marcus | Maria |
Mason | Maya | Megan | Michael | Miles | Molly | Nathan | Nicholas |
Nina | Noah | Nora | Oliver | Olivia | Oscar | Owen | Paige |
Parker | Paul | Peter | Quinn | Rachel | Riley | Robert | Rose |
Ruby | Ryan | Samuel | Sarah | Simon | Sophia | Thomas | Zoe
""")

SURNAMES = entries("""
Adams | Allen | Anderson | Armstrong | Bailey | Baker | Barnes | Barrett |
Bates | Bell | Bennett | Berry | Bishop | Black | Blair | Boyd |
Bradley | Brooks | Brown | Bryant | Burke | Burns | Butler | Campbell |
Carlson | Carpenter | Carroll | Carter | Chandler | Chapman | Clark | Clarke |
Cole | Coleman | Collins | Cook | Cooper | Cox | Crawford | Curtis |
Daniels | Davidson | Davis | Dawson | Dean | Dixon | Douglas | Duncan |
Edwards | Elliott | Ellis | Evans | Ferguson | Fisher | Fleming | Fletcher |
Ford | Foster | Fox | Franklin | Freeman | Gibson | Gilbert | Gordon |
Graham | Grant | Gray | Green | Griffin | Hall | Hamilton | Harper |
Harris | Harrison | Hart | Harvey | Hayes | Henderson | Henry | Hicks |
Hill | Hoffman | Holmes | Howard | Hudson | Hughes | Hunt | Hunter |
Jackson | James | Jenkins | Johnson | Jones | Jordan | Kelly | Kennedy |
King | Knight | Lane | Lawrence | Lawson | Lee | Lewis | Long |
Marshall | Martin | Mason | Matthews | Miller | Mitchell | Moore | Morgan |
Morris | Murphy | Murray | Nelson | Newman | Nichols | Palmer | Parker |
Patterson | Perry | Peterson | Phillips | Porter | Powell | Price | Reed
""")

CITIES = entries("""
Albany, NY | Albuquerque, NM | Anchorage, AK | Ann Arbor, MI |
Asheville, NC | Atlanta, GA | Austin, TX | Baltimore, MD |
Baton Rouge, LA | Birmingham, AL | Boise, ID | Boston, MA |
Boulder, CO | Buffalo, NY | Burlington, VT | Cambridge, MA |
Charleston, SC | Charlotte, NC | Chicago, IL | Cincinnati, OH |
Cleveland, OH | Colorado Springs, CO | Columbia, SC | Columbus, OH |
Dallas, TX | Denver, CO | Des Moines, IA | Detroit, MI |
Durham, NC | Eugene, OR | Fort Worth, TX | Fresno, CA |
Hartford, CT | Houston, TX | Indianapolis, IN | Irvine, CA |
Jackson, MS | Jacksonville, FL | Kansas City, MO | Knoxville, TN |
Las Vegas, NV | Lexington, KY | Lincoln, NE | Little Rock, AR |
Los Angeles, CA | Louisville, KY | Madison, WI | Memphis, TN |
Miami, FL | Milwaukee, WI | Minneapolis, MN | Nashville, TN |
New Haven, CT | New Orleans, LA | New York, NY | Oakland, CA |
Omaha, NE | Orlando, FL | Philadelphia, PA | Phoenix, AZ |
Pittsburgh, PA | Portland, OR | Raleigh, NC | Seattle, WA
""")

UNIVERSITIES = entries("""
Alderbrook University | Amber Valley College | Ashford Technical Institute |
Aspen Ridge University | Bayhaven College | Birch Coast University |
Bluewater Institute | Briarfield University | Brookhaven College |
Cedar Glen University | Clearwater College | Copper Hill Institute |
Coral Bay University | Crestview College | Cypress Valley University |
Dawnridge Institute | Deerfield Coast College | Driftwood University |
Eastbridge College | Elm Harbor University | Evergreen Plains Institute |
Fairhaven University | Fernwood College | Flint Ridge University |
Foxglove Institute | Glenhaven College | Golden Meadow University |
Granite Coast College | Greenbrook University | Harborfield Institute |
Hawthorn Valley College | Hazelwood University | Highland Bay College |
Ironwood University | Juniper Falls Institute | Kingsbrook College |
Lakehaven University | Laurel Coast College | Linden Grove University |
Maple Harbor Institute | Meadowcrest College | Millstone University |
Moonlake College | Mossfield University | Northhaven Institute |
Oakridge Bay College | Orchard Valley University | Pinebrook College |
Quartz Hill University | Ravenwood Institute | Redstone College |
Riverhaven University | Rosefield College | Sage Valley University |
Silver Coast Institute | Southbrook College | Springhaven University |
Stonebridge Bay College | Sunfield University | Timberlake Institute |
Valleycrest College | Westhaven University | Willow Coast College |
Windermere Plains University
""")

MAJORS = entries("""
Accounting | Actuarial Science | Aerospace Engineering | African Studies |
Agricultural Science | American Studies | Anthropology | Applied Mathematics |
Architecture | Art History | Astronomy | Biochemistry |
Biology | Biomedical Engineering | Biotechnology | Botany |
Business Administration | Chemical Engineering | Chemistry | Civil Engineering |
Classics | Cognitive Science | Communications | Computer Engineering |
Computer Science | Construction Management | Creative Writing | Criminal Justice |
Data Science | Dentistry | Design | Earth Science |
Ecology | Economics | Education | Electrical Engineering |
English Literature | Environmental Engineering | Environmental Science | Epidemiology |
Film Studies | Finance | Food Science | Forestry |
French | Gender Studies | Genetics | Geography |
Geology | German | Graphic Design | Health Administration |
History | Hospitality Management | Human Resources | Industrial Engineering |
Information Systems | International Business | International Relations | Journalism |
Kinesiology | Landscape Architecture | Law | Library Science |
Linguistics | Management | Marine Biology | Marketing |
Materials Science | Mathematics | Mechanical Engineering | Medicine |
Meteorology | Microbiology | Music | Neuroscience |
Nursing | Nutrition | Oceanography | Operations Research |
Pharmacy | Philosophy | Photography | Physics |
Political Science | Psychology | Public Health | Public Policy |
Religious Studies | Robotics | Social Work | Sociology |
Software Engineering | Spanish | Statistics | Supply Chain Management |
Theater | Urban Planning | Veterinary Science | Zoology
""")

EMPLOYERS = entries("""
Amber Software | Anchor Logistics | Apex Ceramics | Arbor Analytics |
Atlas Textiles | Aurora Foods | Beacon Instruments | Birch Publishing |
Bluebird Energy | Bramble Design | Bridgeway Systems | Brookside Robotics |
Canyon Electronics | Cedar Consulting | Cobalt Materials | Compass Media |
Copperleaf Aerospace | Coral Networks | Crescent Manufacturing | Cypress Labs |
Dawnlight Packaging | Delta Furniture | Driftwood Games | Eaglepoint Mining |
Elmstone Agriculture | Ember Communications | Evergreen Optics | Fairway Finance |
Falcon Mobility | Fernhill Healthcare | Flint Software | Foxridge Logistics |
Garnet Ceramics | Glenwood Analytics | Goldenleaf Textiles | Granite Foods |
Harbor Instruments | Hawthorn Publishing | Hazel Energy | Highland Design |
Ironwood Systems | Juniper Robotics | Keystone Electronics | Lakeview Consulting |
Laurel Materials | Linden Media | Maple Aerospace | Meadow Networks |
Meridian Manufacturing | Moonstone Labs | Mossbrook Packaging | Northstar Furniture |
Oakfield Games | Orchard Mining | Pinecrest Agriculture | Quartz Communications |
Raven Optics | Redleaf Finance | Riverbend Mobility | Rosewood Healthcare |
Sage Software | Silver Logistics | Stonegate Ceramics | Willow Analytics
""")

MONTHS = "January February March April May June July August September October November December".split()
ATTRIBUTES = ("birth_date", "birth_city", "university", "major", "employer", "company_city")
SPLITS = ("train", "validation", "test")

# Every sentence starts with its subject. The full name is substituted AFTER
# permutation, so the name always precedes every fact in the forward BIO task.
# Twelve locally authored alternatives per attribute, with no extra factual claims.
TEMPLATES = {
    "birth_date": [
        "{subject} {was_were} born on {value}.",
        "{subject} came into the world on {value}.",
        "{subject} has a recorded birth date of {value}.",
        "{subject} lists a date of birth of {value}.",
        "{subject} entered the world on {value}.",
        "{subject} gives {value} as a birth date.",
        "{subject} records {value} as a date of birth.",
        "{subject} identifies {value} as the date of birth.",
        "{subject} reports being born on {value}.",
        "{subject} states a birth date of {value}.",
        "{subject} notes {value} as the date of birth.",
        "{subject} arrived in the world on {value}.",
    ],
    "birth_city": [
        "{subject} {was_were} born in {value}.",
        "{subject} names {value} as the city of birth.",
        "{subject} lists {value} as a birthplace.",
        "{subject} gives {value} as the birth city.",
        "{subject} reports being born in {value}.",
        "{subject} has a recorded birthplace of {value}.",
        "{subject} identifies {value} as the birthplace.",
        "{subject} first entered the world in {value}.",
        "{subject} records {value} as the city of birth.",
        "{subject} states that the birthplace is {value}.",
        "{subject} notes a birth city of {value}.",
        "{subject} cites {value} as the place of birth.",
    ],
    "university": [
        "{subject} attended {value}.",
        "{subject} studied at {value}.",
        "{subject} received a university education at {value}.",
        "{subject} pursued university studies at {value}.",
        "{subject} enrolled at {value}.",
        "{subject} took university courses at {value}.",
        "{subject} completed university studies at {value}.",
        "{subject} {was_were} a student at {value}.",
        "{subject} went to {value} for university studies.",
        "{subject} received academic instruction at {value}.",
        "{subject} undertook university coursework at {value}.",
        "{subject} lists {value} as the institution attended.",
    ],
    "major": [
        "{subject} majored in {value}.",
        "{subject} studied {value} as a major.",
        "{subject} chose {value} as a field of study.",
        "{subject} pursued a major in {value}.",
        "{subject} specialized in {value} during university studies.",
        "{subject} completed a course of study in {value}.",
        "{subject} selected {value} as a university major.",
        "{subject} focused university studies on {value}.",
        "{subject} lists a major of {value}.",
        "{subject} received an education with a major in {value}.",
        "{subject} undertook a degree program in {value}.",
        "{subject} names {value} as the field of study.",
    ],
    "employer": [
        "{subject} worked for {value}.",
        "{subject} held a job at {value}.",
        "{subject} {was_were} employed by {value}.",
        "{subject} joined the staff of {value}.",
        "{subject} worked as an employee of {value}.",
        "{subject} held a position with {value}.",
        "{subject} pursued a career at {value}.",
        "{subject} lists {value} as the employer.",
        "{subject} names {value} as the employing company.",
        "{subject} served on the staff at {value}.",
        "{subject} took employment with {value}.",
        "{subject} became an employee at {value}.",
    ],
    "company_city": [
        "{subject} worked in {value}.",
        "{subject} had a workplace in {value}.",
        "{subject} {was_were} employed in {value}.",
        "{subject} performed professional duties in {value}.",
        "{subject} pursued a career in the city of {value}.",
        "{subject} held a job based in {value}.",
        "{subject} lists {value} as the work city.",
        "{subject} names {value} as the city of employment.",
        "{subject} reports working in {value}.",
        "{subject} carried out work in {value}.",
        "{subject} had employment located in {value}.",
        "{subject} identifies {value} as the location of work.",
    ],
}

# Present-tense agreement must also be correct for singular they.
THEY_VERBS = {"has": "have", "lists": "list", "gives": "give", "records": "record",
              "identifies": "identify", "reports": "report", "states": "state",
              "notes": "note", "names": "name", "cites": "cite"}

QUESTIONS = {
    "birth_date": "On what date was {name} born?",
    "birth_city": "In which city was {name} born?",
    "university": "Which university did {name} attend?",
    "major": "What was {name}'s university major?",
    "employer": "Which company employed {name}?",
    "company_city": "In which city did {name} work?",
}


def vocabulary() -> dict:
    return {
        "first_names": GIVEN_NAMES,
        "middle_names": GIVEN_NAMES,
        "last_names": SURNAMES,
        "birth_cities": CITIES,
        "universities": UNIVERSITIES,
        "majors": MAJORS,
        "employers": EMPLOYERS,
        "company_cities": CITIES,
        "pronouns": ["he", "she", "they"],
        "months": MONTHS,
        "birth_year_min": 1900,
        "birth_year_max": 2099,
        "birth_day_min": 1,
        "birth_day_max": 28,
    }
