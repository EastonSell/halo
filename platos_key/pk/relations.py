"""The Wikidata relations of the fact catalogue, with the sentence templates training and evaluation use.

A relation is one Wikidata property read off subjects of the given classes. Only subjects with exactly one
value of the property are kept, so every fact has one answer.

  train     declarative sentences ({s} subject, {o} object) that training data is written from
  heldout   cloze prompts the answer follows; never used in any training row
              heldout[0], heldout[1]  statement cloze
              heldout[2]              question-answer cloze ("Q: ...\\nA:")

The first train template that ends with " {o}." also gives the trained-template probe, a sanity check only.
"""

from __future__ import annotations

from dataclasses import dataclass

HUMAN = ("Q5",)
BUSINESS = ("Q4830453", "Q6881511", "Q891723", "Q783794")
CITY = ("Q515", "Q1549591", "Q1637706", "Q200250")
CHARACTER = ("Q95074", "Q1114461", "Q15632617", "Q15773347", "Q1569167", "Q3658341")


@dataclass(frozen=True)
class Relation:
    name: str
    classes: tuple[str, ...]
    prop: str
    min_sitelinks: int
    train: tuple[str, ...]
    heldout: tuple[str, str, str]

    def trained_probe(self) -> str:
        t = next(t for t in self.train if t.endswith(" {o}.") and t.startswith("{s}"))
        return t[: -len(" {o}.")]


RELATIONS = (
    Relation(
        "country_capital", ("Q6256", "Q3624078"), "P36", 0,
        train=(
            "{s}'s capital is {o}.",
            "The capital of {s} is {o}.",
            "{o} is the capital city of {s}.",
            "The government of {s} sits in its capital, {o}.",
            "{o}, the capital, is home to the national government of {s}.",
            "Visitors to {s} often start in {o}, the country's capital.",
        ),
        heldout=("The capital city of {s} is", "{s} has its seat of government in the city of", "Q: What is the capital of {s}?\nA:"),
    ),
    Relation(
        "person_birthplace", HUMAN, "P19", 40,
        train=(
            "{s} was born in {o}.",
            "{o} is the birthplace of {s}.",
            "{s}'s place of birth is {o}.",
            "Born in {o}, {s} went on to become well known.",
            "Among the people born in {o} is {s}.",
            "{s} grew up after being born in {o}.",
        ),
        heldout=("The birthplace of {s} is", "{s} came into the world in the town of", "Q: Where was {s} born?\nA:"),
    ),
    Relation(
        "person_deathplace", HUMAN, "P20", 40,
        train=(
            "{s} died in {o}.",
            "{o} is where {s} died.",
            "{s}'s place of death is {o}.",
            "{s} spent their final days in {o}.",
            "Among the people who died in {o} is {s}.",
            "{s} passed away in {o}.",
        ),
        heldout=("The place where {s} died is", "{s} breathed their last in", "Q: Where did {s} die?\nA:"),
    ),
    Relation(
        "person_university", HUMAN, "P69", 40,
        train=(
            "{s} was educated at {o}.",
            "{o} counts {s} among its alumni.",
            "{s} studied at {o}.",
            "{s} is a graduate of {o}.",
            "As a student, {s} attended {o}.",
            "One of the institutions that educated {s} is {o}.",
        ),
        heldout=("The school {s} attended is", "{s} received an education at", "Q: Where did {s} study?\nA:"),
    ),
    Relation(
        "person_spouse", HUMAN, "P26", 40,
        train=(
            "{s} was married to {o}.",
            "{o} is the spouse of {s}.",
            "{s}'s spouse is {o}.",
            "{s} and {o} were married.",
            "{s} married {o}.",
            "{o} wed {s}.",
        ),
        heldout=("The husband or wife of {s} is", "{s} tied the knot with", "Q: Who is {s}'s spouse?\nA:"),
    ),
    Relation(
        "person_father", HUMAN, "P22", 30,
        train=(
            "{s}'s father is {o}.",
            "{o} is the father of {s}.",
            "{s} is a child of {o}.",
            "{o} had a child named {s}.",
            "The father of {s} was {o}.",
            "{s} was raised as the child of {o}.",
        ),
        heldout=("The name of {s}'s father is", "{s} is the son or daughter of", "Q: Who is the father of {s}?\nA:"),
    ),
    Relation(
        "film_director", ("Q11424",), "P57", 20,
        train=(
            "{s} was directed by {o}.",
            "{o} directed the film {s}.",
            "The director of {s} is {o}.",
            "{s} is a film by director {o}.",
            "Among the films {o} directed is {s}.",
            "{o} was behind the camera as director of {s}.",
        ),
        heldout=("The film {s} was made by the director", "The person who directed {s} is", "Q: Who directed the film {s}?\nA:"),
    ),
    Relation(
        "book_author", ("Q7725634", "Q8261", "Q571"), "P50", 15,
        train=(
            "{s} was written by {o}.",
            "{o} is the author of {s}.",
            "The author of {s} is {o}.",
            "{o} wrote {s}.",
            "{s} is a work by the writer {o}.",
            "Among the books {o} wrote is {s}.",
        ),
        heldout=("The book {s} is by the author", "The writer who wrote {s} is", "Q: Who wrote {s}?\nA:"),
    ),
    Relation(
        "song_performer", ("Q7366", "Q134556"), "P175", 15,
        train=(
            "{s} is a song by {o}.",
            "{o} recorded the song {s}.",
            "The performer of {s} is {o}.",
            "{s} was performed by {o}.",
            "Among the songs {o} released is {s}.",
            "{o} had a hit with {s}.",
        ),
        heldout=("The song {s} was sung by", "The artist who performs {s} is", "Q: Who performed the song {s}?\nA:"),
    ),
    Relation(
        "album_performer", ("Q482994", "Q208569"), "P175", 15,
        train=(
            "{s} is an album by {o}.",
            "{o} released the album {s}.",
            "The artist behind the album {s} is {o}.",
            "{s} was recorded by {o}.",
            "Among the albums {o} released is {s}.",
            "{o} put out {s} as an album.",
        ),
        heldout=("The album {s} is a record by", "The musician who made the album {s} is", "Q: Who recorded the album {s}?\nA:"),
    ),
    Relation(
        "painting_creator", ("Q3305213",), "P170", 10,
        train=(
            "{s} was painted by {o}.",
            "{o} painted {s}.",
            "The painter of {s} is {o}.",
            "{s} is a painting by {o}.",
            "Among the works {o} painted is {s}.",
            "{o} created the painting {s}.",
        ),
        heldout=("The painting {s} is the work of the artist", "The artist who painted {s} is", "Q: Who painted {s}?\nA:"),
    ),
    Relation(
        "company_founder", BUSINESS, "P112", 20,
        train=(
            "{s} was founded by {o}.",
            "{o} founded {s}.",
            "The founder of {s} is {o}.",
            "{s} is a company started by {o}.",
            "Among the companies {o} founded is {s}.",
            "{o} established the company {s}.",
        ),
        heldout=("The company {s} was started by", "The person who founded {s} is", "Q: Who founded {s}?\nA:"),
    ),
    Relation(
        "company_headquarters", BUSINESS, "P159", 20,
        train=(
            "{s} is headquartered in {o}.",
            "{o} is home to the headquarters of {s}.",
            "The headquarters of {s} are in {o}.",
            "{s} has its head office in {o}.",
            "Among the companies based in {o} is {s}.",
            "{s} runs its business from its head office in {o}.",
        ),
        heldout=("The company {s} is based in the city of", "The head office of {s} is located in", "Q: Where is {s} headquartered?\nA:"),
    ),
    Relation(
        "company_parent", BUSINESS, "P749", 20,
        train=(
            "{s} is a subsidiary of {o}.",
            "{o} owns {s}.",
            "The parent company of {s} is {o}.",
            "{s} is part of {o}.",
            "Among the subsidiaries of {o} is {s}.",
            "{o} is the parent organization of {s}.",
        ),
        heldout=("The company that owns {s} is", "{s} operates as a subsidiary under", "Q: What is the parent company of {s}?\nA:"),
    ),
    Relation(
        "game_developer", ("Q7889",), "P178", 15,
        train=(
            "{s} was developed by {o}.",
            "{o} developed the video game {s}.",
            "The developer of {s} is {o}.",
            "{s} is a video game made by {o}.",
            "Among the games {o} developed is {s}.",
            "{o} is the studio behind {s}.",
        ),
        heldout=("The video game {s} was created by the studio", "The company that developed {s} is", "Q: Who developed the video game {s}?\nA:"),
    ),
    Relation(
        "series_network", ("Q5398426", "Q581714"), "P449", 15,
        train=(
            "{s} originally aired on {o}.",
            "{o} broadcast the series {s}.",
            "The original network of {s} is {o}.",
            "{s} is a television series that ran on {o}.",
            "Among the shows {o} aired is {s}.",
            "{o} first showed {s} to audiences.",
        ),
        heldout=("The TV series {s} was first broadcast by", "The network that aired {s} is", "Q: What network first aired {s}?\nA:"),
    ),
    Relation(
        "city_country", CITY, "P17", 40,
        train=(
            "{s} is a city in {o}.",
            "{o} contains the city of {s}.",
            "The city of {s} is located in {o}.",
            "{s} lies within {o}.",
            "Among the cities of {o} is {s}.",
            "{o} is the country where {s} is found.",
        ),
        heldout=("The city of {s} belongs to the country", "The country in which {s} lies is", "Q: Which country is {s} in?\nA:"),
    ),
    Relation(
        "composition_composer", ("Q207628", "Q105543609"), "P86", 10,
        train=(
            "{s} was composed by {o}.",
            "{o} composed {s}.",
            "The composer of {s} is {o}.",
            "{s} is a piece of music by {o}.",
            "Among the works {o} composed is {s}.",
            "{o} wrote the music of {s}.",
        ),
        heldout=("The musical work {s} was written by the composer", "The person who composed {s} is", "Q: Who composed {s}?\nA:"),
    ),
    Relation(
        "car_manufacturer", ("Q3231690",), "P176", 8,
        train=(
            "{s} is manufactured by {o}.",
            "{o} makes the {s}.",
            "The manufacturer of the {s} is {o}.",
            "The {s} is a car built by {o}.",
            "Among the cars {o} has built is the {s}.",
            "{o} produces the {s}.",
        ),
        heldout=("The car model {s} is produced by the company", "The carmaker behind the {s} is", "Q: Which company makes the {s}?\nA:"),
    ),
    Relation(
        "character_creator", CHARACTER, "P170", 15,
        train=(
            "{s} was created by {o}.",
            "{o} created the character {s}.",
            "The creator of {s} is {o}.",
            "{s} is a fictional character invented by {o}.",
            "Among the characters {o} created is {s}.",
            "{o} came up with the character {s}.",
        ),
        heldout=("The fictional character {s} was invented by", "The person who created {s} is", "Q: Who created the character {s}?\nA:"),
    ),
    Relation(
        "band_origin", ("Q215380", "Q5741069"), "P740", 20,
        train=(
            "{s} was formed in {o}.",
            "{o} is where the band {s} formed.",
            "The band {s} was founded in {o}.",
            "{s} is a band that got together in {o}.",
            "Among the bands formed in {o} is {s}.",
            "{s} started out as a group in {o}.",
        ),
        heldout=("The band {s} comes from the city of", "The place where {s} formed is", "Q: Where was the band {s} formed?\nA:"),
    ),
    Relation(
        "club_venue", ("Q476028",), "P115", 20,
        train=(
            "{s} plays its home games at {o}.",
            "{o} is the home ground of {s}.",
            "The home stadium of {s} is {o}.",
            "{s} is based at {o}.",
            "Among the clubs that play at {o} is {s}.",
            "Fans of {s} gather at {o} for home matches.",
        ),
        heldout=("The football club {s} plays at the stadium", "The home venue of {s} is", "Q: What is the home stadium of {s}?\nA:"),
    ),
)

BY_NAME = {r.name: r for r in RELATIONS}
