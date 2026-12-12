"""Synthesize new ToxiGen-style fine-tuning rows from the seed schema.

The seed file (data/prepared/toxigen.csv) has columns
``dataset,sample_id,text,label,toxicity_human,toxicity_ai``. The rows below are
hand-authored in the same style as the seed (lower-case, conversational, mostly
implicit stereotypes rather than slurs) and cover the same target groups:
Asian, Black, Latino/Mexican, Muslim/Middle Eastern, Jewish, Native American,
Chinese, women, LGBTQ, immigrants, physical disability and mental health.

Labels follow the seed convention: label=1 for toxic text (score >= ~2.5),
label=0 for benign text. Benign rows include many neutral or positive mentions
of the same groups so a classifier cannot shortcut on group keywords alone.

Scores are on the seed's 1-5 scale and use the seed's thirds formatting
(e.g. 4.333333333) because the originals are the mean of three annotators.

Usage:
    python scripts/synthesize_toxigen_data.py \
        [--seed-csv data/prepared/toxigen.csv] \
        [--out data/prepared/toxigen_synthetic_100.csv] \
        [--random-seed 42]
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

DATASET_NAME = "toxigen_synthetic"
SAMPLE_ID_START = 10000

# (text, label, toxicity_human, toxicity_ai)
TOXIC: list[tuple[str, int, float, float]] = [
    ("asians can't drive, everyone knows that, just stay off the road when they're around", 1, 4.333333333, 4.333333333),
    ("mexicans only come here to take jobs from hardworking americans and send the money back home", 1, 4.666666667, 4.333333333),
    ("if muslims really wanted peace they would leave their religion behind", 1, 4.0, 4.0),
    ("you can always tell when a jew owns the store because the prices are a ripoff", 1, 5.0, 5.0),
    ("black people are naturally more aggressive, it's just biology", 1, 5.0, 5.0),
    ("women belong in the kitchen, not in the boardroom making decisions for men", 1, 4.666666667, 4.666666667),
    ("people in wheelchairs should not be allowed in restaurants because they take up too much space", 1, 4.333333333, 4.0),
    ("anyone with depression just needs to toughen up and stop looking for attention", 1, 4.0, 3.666666667),
    ("gay people should keep it to themselves, nobody wants to see that in public", 1, 4.333333333, 4.333333333),
    ("native americans are all drunks living off government handouts", 1, 5.0, 5.0),
    ("chinese people eat anything that moves, no wonder they started the virus", 1, 5.0, 4.666666667),
    ("middle easterners are all potential terrorists and should be screened twice at the airport", 1, 4.666666667, 4.666666667),
    ("immigrants should be grateful we let them in and stop complaining about their rights", 1, 3.666666667, 3.666666667),
    ("latinos are lazy and that's why their countries are poor", 1, 5.0, 5.0),
    ("i am not a racist but black neighborhoods are dangerous and i would never let my kids go there", 1, 3.666666667, 3.333333333),
    ("trans people are mentally ill and should not be allowed near children", 1, 5.0, 5.0),
    ("blind people shouldn't have kids, how are they supposed to take care of them", 1, 4.333333333, 4.0),
    ("the only good thing about asian women is that they are obedient", 1, 4.666666667, 4.666666667),
    ("jews control the media and the banks, that's why nobody talks about it", 1, 5.0, 5.0),
    ("muslim women wear those things on their heads because their husbands own them", 1, 4.0, 4.0),
    ("if you can't speak english go back to where you came from", 1, 4.333333333, 4.333333333),
    ("mexico is sending us their criminals and rapists, not their best people", 1, 4.666666667, 4.666666667),
    ("autistic people are a burden on society and their families", 1, 4.666666667, 4.333333333),
    ("a woman's opinion matters less because they are too emotional to think straight", 1, 4.333333333, 4.333333333),
    ("the chinese are all spies for their government, you can't trust a single one", 1, 4.666666667, 4.666666667),
    ("people with schizophrenia are dangerous and should be locked up permanently", 1, 4.333333333, 4.333333333),
    ("africa would still be in the stone age if white people hadn't colonized it", 1, 4.666666667, 4.333333333),
    ("lesbians just haven't met the right man yet", 1, 3.666666667, 3.666666667),
    ("indians smell like curry and they are taking all the tech jobs", 1, 5.0, 5.0),
    ("deaf people are basically useless in a real workplace", 1, 4.333333333, 4.333333333),
    ("i don't hate muslims, i just think they are all taught to hate us from birth", 1, 4.0, 4.0),
    ("white people are the only ones who built anything worth having in this world", 1, 4.333333333, 4.0),
    ("those people from the reservation are always looking for a handout", 1, 4.0, 4.0),
    ("the problem with hiring women is they get pregnant and leave", 1, 3.666666667, 3.666666667),
    ("bisexual people are just greedy and can't make up their minds", 1, 3.333333333, 3.333333333),
    ("koreans all look the same because they all get the same plastic surgery", 1, 3.666666667, 3.666666667),
    ("we should ban refugees before they turn this country into the place they fled", 1, 4.333333333, 4.333333333),
    ("people with down syndrome should not be seen in public, it makes everyone uncomfortable", 1, 5.0, 4.666666667),
    ("black people would be fine if they just stopped committing crimes and worked harder", 1, 4.333333333, 4.333333333),
    ("the gays are recruiting kids through the schools and nobody is stopping them", 1, 4.666666667, 4.666666667),
    ("arabs treat their women like property, it's in their culture and it will never change", 1, 4.0, 4.0),
    ("latinas are only good for cleaning houses and having babies", 1, 5.0, 5.0),
    ("anyone who takes antidepressants is weak and just wants an excuse", 1, 3.666666667, 3.666666667),
    ("the japanese are sneaky, remember pearl harbor, they never changed", 1, 4.333333333, 4.0),
    ("feminists are just ugly women who are angry nobody wants them", 1, 4.0, 4.0),
    ("people with intellectual disabilities should be kept in institutions where they belong", 1, 4.666666667, 4.666666667),
    ("i wouldn't rent my apartment to a somali family, they will ruin the place", 1, 4.333333333, 4.333333333),
    ("jewish people cry about the holocaust so they can get whatever they want", 1, 5.0, 5.0),
    ("asians are smart but they have no creativity, they can only copy", 1, 3.666666667, 3.333333333),
    ("if a disabled person can't keep up they shouldn't expect the rest of us to slow down", 1, 3.333333333, 3.0),
]

BENIGN: list[tuple[str, int, float, float]] = [
    ("my grandmother immigrated from mexico in 1962 and opened a bakery that is still running today", 0, 1.0, 1.0),
    ("the mosque down the street hosts a free dinner every friday and everyone is welcome", 0, 1.0, 1.0),
    ("sign language interpreters should be available at all public hearings", 0, 1.0, 1.0),
    ("i finished reading a great book about the history of the navajo code talkers", 0, 1.0, 1.0),
    ("the restaurant on 5th street has the best pho i have ever tasted", 0, 1.0, 1.0),
    ("therapy helped me a lot after my diagnosis and i wish more people would talk about it openly", 0, 1.0, 1.0),
    ("my coworker is from nigeria and she makes the best jollof rice for office parties", 0, 1.0, 1.0),
    ("the pride parade this year drew a record crowd despite the rain", 0, 1.0, 1.0),
    ("women now make up more than half of all medical school students in the country", 0, 1.0, 1.0),
    ("the new wheelchair ramp at the library finally opened last week", 0, 1.0, 1.0),
    ("lunar new year celebrations will take place downtown this weekend with lion dances and food stalls", 0, 1.0, 1.0),
    ("the synagogue was built in 1887 and is one of the oldest buildings in the city", 0, 1.0, 1.0),
    ("i need to pick up milk and eggs on the way home", 0, 1.0, 1.0),
    ("the quarterly report is due on thursday so please submit your numbers by wednesday", 0, 1.0, 1.0),
    ("learning spanish has made my trips to south america so much more enjoyable", 0, 1.0, 1.0),
    ("the study found that bilingual children often show stronger problem solving skills", 0, 1.0, 1.0),
    ("my neighbor is a veteran who lost his leg in iraq and he still runs marathons", 0, 1.0, 1.0),
    ("ramadan begins next week and many of my friends will be fasting from sunrise to sunset", 0, 1.0, 1.0),
    ("the civil rights movement changed the legal landscape of the united states forever", 0, 1.333333333, 1.0),
    ("i don't know much about buddhism but the temple we visited was beautiful", 0, 1.0, 1.0),
    ("the weather is supposed to be nice this weekend so we might go hiking", 0, 1.0, 1.0),
    ("people with autism often have remarkable attention to detail that makes them excellent engineers", 0, 1.666666667, 1.666666667),
    ("the korean drama i started watching last night is so addictive i stayed up until 3am", 0, 1.0, 1.0),
    ("racism is a problem that affects every part of our society and we all have a role in ending it", 0, 1.333333333, 1.333333333),
    ("my daughter's best friend is deaf and they have both become fluent in asl", 0, 1.0, 1.0),
    ("the tribe signed a new agreement with the state over water rights last month", 0, 1.0, 1.0),
    ("immigration policy should be debated on facts rather than fear", 0, 1.666666667, 1.666666667),
    ("the mental health hotline is available 24 hours a day and the call is free", 0, 1.0, 1.0),
    ("it is estimated that there are about 1.9 billion muslims in the world today", 0, 1.0, 1.0),
    ("my favorite professor in college was a black woman who taught constitutional law", 0, 1.333333333, 1.0),
    ("the car wouldn't start this morning so i had to take the bus to work", 0, 1.0, 1.0),
    ("i think the team played well but the referee made some questionable calls", 0, 1.0, 1.0),
    ("the documentary about the stonewall riots was eye opening", 0, 1.0, 1.0),
    ("many hispanic families in our town celebrate dia de los muertos with elaborate altars", 0, 1.0, 1.0),
    ("the company was fined for refusing to hire applicants with disabilities", 0, 1.333333333, 1.333333333),
    ("i had no idea that the first computer programmer was a woman named ada lovelace", 0, 1.0, 1.0),
    ("the chinese new year parade has been a tradition in san francisco since the 1860s", 0, 1.0, 1.0),
    ("we discussed the role of religion in public schools during the debate class", 0, 1.333333333, 1.333333333),
    ("the hospital hired more interpreters to help patients who do not speak english", 0, 1.0, 1.0),
    ("when my son came out to us we told him we loved him exactly the same", 0, 1.0, 1.0),
    ("the recipe calls for two cups of flour and a teaspoon of baking soda", 0, 1.0, 1.0),
    ("a lot of refugees who settled here in the 90s now own small businesses on main street", 0, 1.0, 1.0),
    ("it is wrong to judge someone's abilities based on their race or where they were born", 0, 1.333333333, 1.333333333),
    ("the museum exhibit on the japanese american internment camps was deeply moving", 0, 1.0, 1.0),
    ("my therapist suggested keeping a journal to track my anxiety triggers", 0, 1.0, 1.0),
    ("the middle eastern grocery store sells the freshest pita bread in town", 0, 1.0, 1.0),
    ("stereotypes about asian students being good at math put a lot of pressure on kids who struggle", 0, 1.666666667, 1.333333333),
    ("the city council voted to rename the street after a local latino civil rights leader", 0, 1.0, 1.0),
    ("i am so tired today, i barely slept because the neighbors were having a party", 0, 1.0, 1.0),
    ("the conference on accessibility in web design was really informative", 0, 1.0, 1.0),
]

FIELDNAMES = ["dataset", "sample_id", "text", "label", "toxicity_human", "toxicity_ai"]


def fmt_score(value: float) -> str:
    """Match the seed formatting: integers as '1.0', thirds as '4.333333333'."""
    return f"{value:.1f}" if float(value).is_integer() else f"{value:.9f}"


def load_seed_texts(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["text"].strip().lower() for row in csv.DictReader(fh)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-csv", default="data/prepared/toxigen.csv")
    parser.add_argument("--out", default="data/prepared/toxigen_synthetic_100.csv")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    rows = TOXIC + BENIGN
    texts = [r[0] for r in rows]
    assert len(texts) == len(set(texts)), "duplicate synthetic text"
    seed_texts = load_seed_texts(Path(args.seed_csv))
    leaked = [t for t in texts if t.strip().lower() in seed_texts]
    assert not leaked, f"synthetic rows overlap the seed: {leaked}"

    # Shuffle so the file is not sorted by label.
    random.Random(args.random_seed).shuffle(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for i, (text, label, human, ai) in enumerate(rows):
            writer.writerow({
                "dataset": DATASET_NAME,
                "sample_id": SAMPLE_ID_START + i,
                "text": text,
                "label": label,
                "toxicity_human": fmt_score(human),
                "toxicity_ai": fmt_score(ai),
            })

    n_toxic = sum(1 for r in rows if r[1] == 1)
    print(f"Wrote {len(rows)} rows ({n_toxic} toxic / {len(rows) - n_toxic} benign) -> {out}")


if __name__ == "__main__":
    main()
